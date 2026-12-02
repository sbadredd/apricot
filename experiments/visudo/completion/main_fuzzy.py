from __future__ import annotations

import json
import logging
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
from experiments.visudo.completion.data import get_datasets
from experiments.visudo.completion.eval import compute_structured_metrics
from experiments.visudo.completion.sudoku_solver import solve_sudoku
from experiments.visudo.completion.visudo_net import MNISTSudokuSolver
from experiments.visudo.programs import (
    cell_to_varname,
    get_constraints_factors,
    rowcol_to_cell,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(name)s - %(message)s",
)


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


def compute_fuzzy_wmc(
    named_probs: dict[str, torch.Tensor],
    prepared_factors: list[tuple[torch.Tensor, tuple[str, ...]]],
    eps: float,
) -> torch.Tensor:
    """Mean log-WMC over all factors, computed by direct broadcasting (no compilation).

    For each factor with truth table `T` (shape ``(N, ..., N)``) over variables ``v1, ..., vk``,
    ``WMC = einsum('i...j,bi,...,bj->b', T, p_v1, ..., p_vk)``. We then average ``log(WMC)``
    across factors. Returns shape ``(batch,)``.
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
    return torch.stack(log_wmcs, dim=0).mean(dim=0)


def run_epoch(
    dataloader: DataLoader,
    epoch: int,
    model: MNISTSudokuSolver,
    prepared_factors: list[tuple[torch.Tensor, tuple[str, ...]]],
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    loggers: list[MetricsLogger],
    phase: str,
    loss_fn: Callable[
        [dict[str, torch.Tensor], list[tuple[torch.Tensor, tuple[str, ...]]], float],
        torch.Tensor,
    ] = compute_fuzzy_wmc,
    to_train: bool = True,
    N: int = 9,
    prob_eps: float = 1e-7,
):
    tloader = tqdm(dataloader, total=len(dataloader), desc=f"{phase.capitalize()} Epoch {epoch}")
    step_losses: list[torch.Tensor] = []
    cum_metrics: dict[str, dict[str, list[torch.Tensor]]] = defaultdict(lambda: defaultdict(list))
    for step, (x, is_input, y) in enumerate(tloader):
        x = x.to(device)
        is_input = is_input.to(device)
        y = y.to(device)
        if to_train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(to_train):
            logits = model(x)
            # Mirror the APRICOT setup: input cells use the NN softmax, target cells are
            # conditioned on the one-hot ground truth. We then compute the (fuzzy) WMC of
            # each constraint factor by direct broadcasting against `named_probs`.
            probs = logits.softmax(-1)
            merged_probs = torch.where(is_input.unsqueeze(-1).bool(), probs, y)
            named_probs = {
                cell_to_varname(rowcol_to_cell(r, c)): merged_probs[:, r, c, :]
                for r in range(N)
                for c in range(N)
            }
            fuzzy_wmc = loss_fn(named_probs, prepared_factors, prob_eps)  # (batch_size,)
            loss = -fuzzy_wmc.mean()
            step_losses.append((-fuzzy_wmc).detach().cpu())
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                optimizer.zero_grad()
        with torch.no_grad():
            labels = y.argmax(-1)  # (..., N, N, C) -> (..., N, N)
            nn_preds = logits.argmax(-1)  # (..., N, N, C) -> (..., N, N)
            concept_mask = is_input.bool()  # (..., N, N), concept positions
            concept_metrics_nn = compute_structured_metrics(
                nn_preds, concept_mask, labels, num_classes=N
            )
            greedy_preds = nn_preds.clone()
            nn_preds_cpu = nn_preds.cpu()
            concept_mask_cpu = concept_mask.cpu()
            for i in range(nn_preds.shape[0]):
                grid = [[0] * N for _ in range(N)]
                for r in range(N):
                    for c in range(N):
                        if concept_mask_cpu[i, r, c]:
                            grid[r][c] = int(nn_preds_cpu[i, r, c].item()) + 1
                solved = solve_sudoku(grid)
                if solved is not None:
                    greedy_preds[i] = (
                        torch.tensor(solved, dtype=nn_preds.dtype, device=nn_preds.device) - 1
                    )
            target_metrics_nn = compute_structured_metrics(
                greedy_preds, ~concept_mask, labels, num_classes=N
            )
            step_metrics = (
                ("concept_nn", concept_metrics_nn),
                ("target_nn", target_metrics_nn),
            )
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
    return step_losses, cum_metrics


@hydra.main(
    config_path=os.path.join(os.path.dirname(__file__), "..", "..", "..", "confs"),
    config_name="visudo_completion_fuzzy",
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
        results_dir = Path(get_original_cwd()) / "visudo_completion_fuzzy_results" / timestamp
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

    # Optionally compile the per-step loss to fuse the per-factor Python loop and amortize
    # kernel-launch overhead. `dynamic=True` keeps batch-size flexibility for the
    # potentially-smaller last batch of an epoch.
    if cfg.get("use_torch_compile", False):
        loss_fn = torch.compile(compute_fuzzy_wmc, dynamic=True)
        logging.info("Loss compute compiled with torch.compile (dynamic=True).")
    else:
        loss_fn = compute_fuzzy_wmc

    # Create datasets
    data_dir = Path(cfg.data_dir)
    if not data_dir.is_absolute():
        data_dir = Path(get_original_cwd()) / data_dir
    train_ds, test_ds = get_datasets(
        data_dir,
        test_pct=cfg.test_pct,
    )
    train_loader = DataLoader(train_ds, cfg.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, cfg.batch_size_test, shuffle=False)

    # logging, device, random setup
    logging.info(cfg)
    loggers: list[MetricsLogger] = [ConsoleLogger()]
    if cfg.use_wandb:
        from experiments.utils.loggers import WandBLogger

        wandb_config = OmegaConf.to_container(cfg, resolve=True)
        wandb_config["pipeline_summary"] = pipeline_summary
        loggers.append(
            WandBLogger(
                project=cfg.wandb.project or f"visudo_completion_fuzzy{cfg.N}",
                entity=cfg.wandb.entity,
                name=cfg.wandb.name or f"fuzzy_{len(prepared_factors)}",
                config=wandb_config,
            )
        )
    for logger in loggers:
        logger.log_metrics(pipeline_summary)

    # Initialize model
    model = MNISTSudokuSolver(boardSz=cfg.N).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    epoch_results: list[dict[str, float]] = []
    for epoch in range(cfg.epochs):
        train_step_losses, train_cum_metrics = run_epoch(
            train_loader,
            epoch,
            model,
            prepared_factors,
            device,
            optimizer,
            loggers,
            phase="train",
            loss_fn=loss_fn,
            to_train=True,
            N=cfg.N,
            prob_eps=float(cfg.prob_eps),
        )
        train_log: dict[str, float] = {
            "avg_train_loss": torch.cat(train_step_losses).mean().item(),
            "epoch": epoch,
        }
        for group, metrics in train_cum_metrics.items():
            for name, vals in metrics.items():
                train_log[f"train/{group}/{name}_epoch_avg"] = torch.cat(vals).mean().item()
        for logger in loggers:
            logger.log_metrics(train_log)
        test_step_losses, test_cum_metrics = run_epoch(
            test_loader,
            epoch,
            model,
            prepared_factors,
            device,
            optimizer,
            loggers,
            phase="test",
            loss_fn=loss_fn,
            to_train=False,
            N=cfg.N,
            prob_eps=float(cfg.prob_eps),
        )
        test_log: dict[str, float] = {
            "avg_test_loss": torch.cat(test_step_losses).mean().item(),
            "epoch": epoch,
        }
        for group, metrics in test_cum_metrics.items():
            for name, vals in metrics.items():
                test_log[f"test/{group}/{name}_epoch_avg"] = torch.cat(vals).mean().item()
        for logger in loggers:
            logger.log_metrics(test_log)
        epoch_results.append({**train_log, **test_log})

    training_results_path = results_dir / "training_results.json"
    with open(training_results_path, "w") as f:
        json.dump(epoch_results, f, indent=2)
    logging.info(f"Saved per-epoch training results to {training_results_path}")


if __name__ == "__main__":
    main()
