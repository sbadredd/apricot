from __future__ import annotations

import json
import logging
import math
import os
import random
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Callable

import hydra
import numpy as np
import torch
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from symtt.symbolic import SymTensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from experiments.utils.loggers import ConsoleLogger, MetricsLogger
from experiments.utils.metrics import binary_auroc, permuted_concept_acc
from experiments.visudo.classification.mnist_net import MNIST_Net
from experiments.visudo.classification.parse_data import get_datasets
from experiments.visudo.programs import all_constraints, get_constraints_factors

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(name)s - %(message)s",
)


def get_constraint_pairs(N: int) -> torch.Tensor:
    """Returns (M, 2) long tensor of cell index pairs that should be pairwise distinct."""
    if N == 4:
        block_rows, block_cols = 2, 2
    elif N == 6:
        block_rows, block_cols = 2, 3
    elif N == 9:
        block_rows, block_cols = 3, 3
    else:
        raise ValueError(f"Unsupported board size N={N}")
    pairs = all_constraints(N, block_rows, block_cols)
    return torch.tensor(pairs, dtype=torch.long)


def greedy_valid_prediction(probs: torch.Tensor, constraint_pairs: torch.Tensor) -> torch.Tensor:
    """Argmax-classify each cell and check if the resulting grid satisfies all pairwise-distinct
    constraints. Returns a (B,) bool tensor: True iff every constraint is satisfied."""
    pred = probs.argmax(dim=-1)  # (B, N*N)
    cells_a = pred[:, constraint_pairs[:, 0]]
    cells_b = pred[:, constraint_pairs[:, 1]]
    return (cells_a != cells_b).all(dim=-1)


def prepare_factors(
    factors: list[SymTensor], device: torch.device
) -> list[tuple[torch.Tensor, tuple[str, ...]]]:
    """Cast each factor's truth table to float on `device` and pair it with its var names.

    The pre-cast tensor is reused across every batch; only `named_probs` change per step.
    """
    prepared: list[tuple[torch.Tensor, tuple[str, ...]]] = []
    for f in factors:
        t = f.tensor.to(device=device, dtype=torch.float32)
        prepared.append((t, tuple(f.names)))
    return prepared


def compute_fuzzy_log_wmc(
    named_probs: dict[str, torch.Tensor],
    prepared_factors: list[tuple[torch.Tensor, tuple[str, ...]]],
    eps: float,
) -> torch.Tensor:
    """Per-factor log-WMC computed by direct broadcasting (no compilation).

    For each factor with truth table `T` (shape ``(N, ..., N)``) over variables ``v1, ..., vk``,
    ``WMC = einsum('i...j,bi,...,bj->b', T, p_v1, ..., p_vk)``. We then take the log of each
    per-factor WMC. Returns shape ``(batch, n_factors)`` so the caller can decide how to
    aggregate (sum/mean) across factors.
    """
    log_wmcs: list[torch.Tensor] = []
    letters = "ijklmnop"
    for tensor, names in prepared_factors:
        k = len(names)
        assert k <= len(letters), f"Factor arity {k} exceeds the supported letter pool"
        factor_subscript = letters[:k]
        prob_subscripts = ",".join(f"b{c}" for c in factor_subscript)
        eq = f"{factor_subscript},{prob_subscripts}->b"
        operands = [tensor] + [named_probs[n] for n in names]
        wmc = torch.einsum(eq, *operands)  # (batch,)
        log_wmcs.append(torch.log(wmc.clamp(min=eps)))
    return torch.stack(log_wmcs, dim=-1)


def run_epoch(
    dataloader: DataLoader,
    epoch: int,
    model: MNIST_Net,
    prepared_factors: list[tuple[torch.Tensor, tuple[str, ...]]],
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    loggers: list[MetricsLogger],
    phase: str,
    log_wmc_fn: Callable[
        [dict[str, torch.Tensor], list[tuple[torch.Tensor, tuple[str, ...]]], float],
        torch.Tensor,
    ] = compute_fuzzy_log_wmc,
    constraint_pairs: torch.Tensor | None = None,
    to_train: bool = True,
    N: int = 9,
    prob_eps: float = 1e-7,
):
    tloader = tqdm(dataloader, total=len(dataloader), desc=f"{phase.capitalize()} Epoch {epoch}")
    step_losses: list[torch.Tensor] = []
    cum_metrics: dict[str, dict[str, list[torch.Tensor]]] = defaultdict(lambda: defaultdict(list))
    all_scores: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    # Pooled over the epoch: one relabelling for the whole eval set, not per batch.
    confusion = torch.zeros(N, N, dtype=torch.float, device=device)
    for step, (grids, label, cells) in enumerate(tloader):
        grids = grids.to(device)
        label = label.to(device).float()
        if to_train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(to_train):
            probs = model(grids)  # (B, N*N, N), softmax
            named_probs = {f"i{k}": probs[:, k, :] for k in range(N * N)}
            log_p_per_factor = log_wmc_fn(named_probs, prepared_factors, prob_eps)  # (B, F)
            log_p = log_p_per_factor.sum(dim=-1)  # (B,)
            # TODO: Add negatives
            loss = -(label * log_p).mean()
            step_losses.append(loss.detach().cpu().reshape(1))
            if to_train:
                loss.backward()
            loss_val = loss.item()
            grad_l2 = 0.0
            n_zero_grad, n_with_grad, n_nan_grad = 0, 0, 0
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    g = p.grad.detach()
                    grad_l2 += g.pow(2).sum().item()
                    n_with_grad += 1
                    if not torch.isfinite(g).all().item():
                        n_nan_grad += 1
                    if g.abs().max().item() == 0.0:
                        n_zero_grad += 1
            grad_l2 = grad_l2**0.5
            with torch.no_grad():
                avg_max_prob = probs.max(-1).values.mean().item()
                p_l2, p_absmax = 0.0, 0.0
                for p in model.parameters():
                    p_l2 += p.detach().pow(2).sum().item()
                    p_absmax = max(p_absmax, p.detach().abs().max().item())
                p_l2 = p_l2**0.5
            if to_train:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
        with torch.no_grad():
            log_half = torch.log(torch.tensor(0.5, device=log_p.device, dtype=log_p.dtype))
            bin_pred = (log_p > log_half).float()
            greedy_pred = greedy_valid_prediction(probs, constraint_pairs).float()
            fuzzy_wmc = log_p.exp()  # may saturate to 0 for large grids; only used for logging
            all_scores.append(log_p.detach().cpu())
            pred_cells = probs.argmax(-1).reshape(-1)
            confusion.index_put_(
                (cells.to(device).reshape(-1), pred_cells),
                torch.ones_like(pred_cells, dtype=torch.float),
                accumulate=True,
            )
            all_labels.append(label.detach().cpu())
            target_metrics = {
                "accuracy": (bin_pred == label).float(),
                "greedy_accuracy": (greedy_pred == label).float(),
                "tp": ((bin_pred == 1) & (label == 1)).float(),
                "fp": ((bin_pred == 1) & (label == 0)).float(),
                "fn": ((bin_pred == 0) & (label == 1)).float(),
                "tn": ((bin_pred == 0) & (label == 0)).float(),
                "fuzzy_wmc": fuzzy_wmc,
            }
            step_metrics = (("target", target_metrics),)
            for group, metrics in step_metrics:
                for name, val in metrics.items():
                    cum_metrics[group][name].append(val.detach().cpu())
            step_log: dict[str, float] = {
                f"{phase}/loss": loss_val,
                f"{phase}/grad_l2": grad_l2,
                f"{phase}/param_l2": p_l2,
                f"{phase}/param_absmax": p_absmax,
                f"{phase}/zero_grad_frac": (n_zero_grad / n_with_grad) if n_with_grad else 0.0,
                f"{phase}/nan_grad_frac": (n_nan_grad / n_with_grad) if n_with_grad else 0.0,
                f"{phase}/max_prob": avg_max_prob,
                "epoch": epoch,
            }
            for group, metrics in step_metrics:
                for name, val in metrics.items():
                    step_log[f"{phase}/{group}/{name}"] = val.mean().item()
            for logger in loggers:
                logger.log_metrics(step_log)
    epoch_metrics: dict[str, float] = {}
    if confusion.sum() > 0:
        # Puzzle-validity supervision is invariant under relabelling the digits, so
        # raw agreement is near-chance even for a good encoder; the matched figure is
        # the meaningful one. Both are logged.
        epoch_metrics[f"{phase}/concept_acc_permuted"] = permuted_concept_acc(confusion)
        epoch_metrics[f"{phase}/concept_acc_raw"] = float(
            confusion.diagonal().sum() / confusion.sum()
        )
    if all_scores:
        auroc = binary_auroc(torch.cat(all_scores), torch.cat(all_labels))
        if math.isfinite(auroc):
            epoch_metrics[f"{phase}/auroc"] = auroc
    return step_losses, cum_metrics, epoch_metrics


@hydra.main(
    config_path=os.path.join(os.path.dirname(__file__), "..", "..", "..", "confs"),
    config_name="visudo_classification_fuzzy",
)
def main(cfg: DictConfig):

    device = torch.device(cfg.device)
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))
    # torch.backends.cudnn.deterministic = True

    # Resolve results directory
    cfg_results_dir = cfg.get("results_dir", None)
    if cfg_results_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        results_dir = Path(get_original_cwd()) / "visudo_classification_fuzzy_results" / timestamp
    else:
        results_dir = Path(cfg_results_dir)
        if not results_dir.is_absolute():
            results_dir = Path(get_original_cwd()) / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Saving results to {results_dir}")

    # No compilation: just take the raw constraint factors and prep their tensors on-device.
    factors = get_constraints_factors(cfg.N)
    prepared_factors = prepare_factors(factors, device)
    pipeline_summary: dict[str, float] = {
        "pipeline/num_factors": len(prepared_factors),
    }
    logging.info(f"Pipeline summary: {pipeline_summary}")

    # Optionally compile the per-step log-WMC computation. `dynamic=True` keeps batch-size
    # flexibility for the (potentially smaller) last batch of an epoch.
    if cfg.get("use_torch_compile", False):
        log_wmc_fn = torch.compile(compute_fuzzy_log_wmc, dynamic=True)
        logging.info("log-WMC compute compiled with torch.compile (dynamic=True).")
    else:
        log_wmc_fn = compute_fuzzy_log_wmc

    # Datasets
    train_ds, valid_ds, test_ds = get_datasets(
        split=int(cfg.data_split),
        numTrain=str(cfg.data_num_train),
        basepath=str(cfg.data_basepath)
        if Path(str(cfg.data_basepath)).is_absolute()
        else str(Path(get_original_cwd()) / str(cfg.data_basepath)),
        dimension=int(cfg.N),
        overlap=str(cfg.data_overlap),
        use_negative_train=bool(cfg.train_negatives),
    )
    eval_ds = test_ds if cfg.use_test_for_eval else valid_ds
    eval_phase = "test" if cfg.use_test_for_eval else "val"

    train_loader = DataLoader(train_ds, cfg.batch_size, shuffle=True)
    eval_loader = DataLoader(eval_ds, cfg.batch_size_test, shuffle=False)

    logging.info(cfg)
    loggers: list[MetricsLogger] = [ConsoleLogger()]
    if cfg.use_wandb:
        from experiments.utils.loggers import WandBLogger

        wandb_config = OmegaConf.to_container(cfg, resolve=True)
        wandb_config["pipeline_summary"] = pipeline_summary
        loggers.append(
            WandBLogger(
                project=cfg.wandb.project or f"visudo_classification_fuzzy{cfg.N}",
                entity=cfg.wandb.entity,
                name=cfg.wandb.name or f"fuzzy_{len(prepared_factors)}",
                config=wandb_config,
            )
        )
    for logger in loggers:
        logger.log_metrics(pipeline_summary)

    # Constraint pairs for the greedy-prediction accuracy metric.
    constraint_pairs = get_constraint_pairs(int(cfg.N)).to(device)

    # Initialize model
    model = MNIST_Net(N=cfg.N).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    epoch_results: list[dict[str, float]] = []
    for epoch in range(cfg.epochs):
        train_step_losses, train_cum_metrics, train_epoch_metrics = run_epoch(
            train_loader,
            epoch,
            model,
            prepared_factors,
            device,
            optimizer,
            loggers,
            phase="train",
            log_wmc_fn=log_wmc_fn,
            constraint_pairs=constraint_pairs,
            to_train=True,
            N=cfg.N,
            prob_eps=float(cfg.prob_eps),
        )
        train_log: dict[str, float] = {
            "avg_train_loss": torch.cat(train_step_losses).mean().item(),
            "epoch": epoch,
            **train_epoch_metrics,
        }
        for group, metrics in train_cum_metrics.items():
            for name, vals in metrics.items():
                train_log[f"train/{group}/{name}_epoch_avg"] = torch.cat(vals).mean().item()
        for logger in loggers:
            logger.log_metrics(train_log)

        test_every = int(cfg.test_every_n_epochs)
        do_eval = ((epoch + 1) % test_every == 0) or (epoch == cfg.epochs - 1)
        if do_eval:
            eval_step_losses, eval_cum_metrics, eval_epoch_metrics = run_epoch(
                eval_loader,
                epoch,
                model,
                prepared_factors,
                device,
                optimizer,
                loggers,
                phase=eval_phase,
                log_wmc_fn=log_wmc_fn,
                constraint_pairs=constraint_pairs,
                to_train=False,
                N=cfg.N,
                prob_eps=float(cfg.prob_eps),
            )
            eval_log: dict[str, float] = {
                f"avg_{eval_phase}_loss": torch.cat(eval_step_losses).mean().item(),
                "epoch": epoch,
                **eval_epoch_metrics,
            }
            for group, metrics in eval_cum_metrics.items():
                for name, vals in metrics.items():
                    eval_log[f"{eval_phase}/{group}/{name}_epoch_avg"] = (
                        torch.cat(vals).mean().item()
                    )
            for logger in loggers:
                logger.log_metrics(eval_log)
            epoch_results.append({**train_log, **eval_log})
        else:
            epoch_results.append(train_log)

    training_results_path = results_dir / "training_results.json"
    with open(training_results_path, "w") as f:
        json.dump(epoch_results, f, indent=2)
    logging.info(f"Saved per-epoch training results to {training_results_path}")


if __name__ == "__main__":
    main()
