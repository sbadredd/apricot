from __future__ import annotations

import json
import logging
import math
import os
import random
import time
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Callable

import hydra
import klay
import numpy as np
import torch
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from baselines.sdd import CNF
from baselines.sddaco import RoundRecord, SddACO, SddFactor
from experiments.utils.loggers import ConsoleLogger, MetricsLogger
from experiments.utils.metrics import binary_auroc, permuted_concept_acc
from experiments.visudo.classification.mnist_net import MNIST_Net
from experiments.visudo.classification.parse_data import get_datasets
from experiments.visudo.programs import all_constraints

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


def build_klay_module(factors: list[SddFactor], device: torch.device) -> Callable:
    """Compile the list of SDD factors into a single batched KLay torch module.

    Each factor's SDD is added as a separate root, so the module's per-sample output
    is a vector of log-WMCs of length ``len(factors)``. The returned callable is
    ``torch.vmap``-wrapped: call as ``module(log_p_true, log_p_false)`` with both
    arguments shaped ``(batch_size, nb_vars)`` to get ``(batch_size, n_factors)``.
    """
    circuit = klay.Circuit()
    for f in factors:
        circuit.add_sdd(f.sdd)
    module = circuit.to_torch_module(semiring="log").to(device)
    return torch.vmap(module)


def build_log_lit_probs(
    probs: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build batched log-probabilities for the binary literals of the sudoku CNF.

    Variable order matches the CNF encoding ``var_id = k*N + (v+1)`` (1-indexed)
    where ``k = r*N + c`` is the cell index. Flattening ``(B, N*N, N)`` to
    ``(B, N**3)`` lays the binary literals out in that exact order.

    Args:
        probs: (batch, N*N, N) per-cell softmax probabilities.
        eps: clamp probs to ``[eps, 1-eps]`` to keep the log finite.

    Returns:
        ``(log_p_true, log_p_false)``, each of shape ``(batch, N**3)``.
    """
    p_true = probs.clamp(min=eps, max=1.0 - eps)
    log_p_true = p_true.log().flatten(start_dim=1)  # (batch, N**3)
    log_p_false = (1.0 - p_true).log().flatten(start_dim=1)  # (batch, N**3)
    return log_p_true, log_p_false


def run_epoch(
    dataloader: DataLoader,
    epoch: int,
    model: MNIST_Net,
    klay_module: Callable,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    loggers: list[MetricsLogger],
    phase: str,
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
            # SDD-based semantic loss: a single batched call evaluates the log-WMC of
            # every compiled factor against the per-cell softmax distributions.
            log_p_true, log_p_false = build_log_lit_probs(probs, eps=prob_eps)  # each (B, N**3)
            log_wmc_per_factor = klay_module(log_p_true, log_p_false)  # (B, n_factors)
            log_p = log_wmc_per_factor.mean(dim=-1)  # (B,)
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
                f"{phase}/zero_grad_frac": ((n_zero_grad / n_with_grad) if n_with_grad else 0.0),
                f"{phase}/nan_grad_frac": ((n_nan_grad / n_with_grad) if n_with_grad else 0.0),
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
    config_name="visudo_classification_sddaco",
)
def main(cfg: DictConfig):

    device = torch.device(cfg.device)
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))
    # torch.backends.cudnn.enabled = False
    # torch.backends.cudnn.deterministic = True

    # Resolve results directory
    cfg_results_dir = cfg.get("results_dir", None)
    if cfg_results_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        results_dir = Path(get_original_cwd()) / "visudo_classification_sddaco_results" / timestamp
    else:
        results_dir = Path(cfg_results_dir)
        if not results_dir.is_absolute():
            results_dir = Path(get_original_cwd()) / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Saving results to {results_dir}")

    # SDD compilation via SddACO. Mirror mc_sddaco.py's setup.
    cwd = get_original_cwd()
    cnf_path = os.path.join(cwd, "data", "sudoku", f"sudoku_{cfg.N}.cnf")
    cnf = CNF.from_dimacs(cnf_path)
    logging.info(f"Loaded CNF: nb_vars={cnf.nb_vars}, nb_clauses={cnf.nb_clauses()}")
    assert cnf.nb_vars == cfg.N**3, (
        f"Expected nb_vars=N**3={cfg.N**3} for the binary sudoku encoding, got {cnf.nb_vars}"
    )

    run_id = f"{int(time.time())}_{os.getpid()}"
    tracker_dir = os.path.join(cwd, cfg.sddaco.tracker_dir, f"N{cfg.N}_classification")
    os.makedirs(tracker_dir, exist_ok=True)
    tracker_path = os.path.join(tracker_dir, f"{run_id}.json")

    rounds_log: list[dict] = []
    tracker_state = {
        "run_id": run_id,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "nb_vars": cnf.nb_vars,
        "nb_clauses": cnf.nb_clauses(),
        "rounds": rounds_log,
    }

    def write_tracker() -> None:
        tmp = tracker_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(tracker_state, f, indent=2)
        os.replace(tmp, tracker_path)

    write_tracker()
    logging.info(f"Tracker path: {tracker_path}")

    aco = SddACO(
        cnf=cnf,
        matchmaking=cfg.sddaco.matchmaking,
        exact_matching=cfg.sddaco.exact_matching,
        seed=cfg.seed,
    )

    pipeline_summary: dict[str, float] = {}

    def on_round(record: RoundRecord) -> None:
        log_mc = record.log_mc_estimate
        mc_estimate = math.exp(log_mc) if log_mc < 700 else None
        entry = {
            "round": record.round,
            "remaining_factors": record.remaining_factors,
            "log_mc_estimate": log_mc,
            "mc_estimate": mc_estimate,
            "round_time_s": record.round_time_s,
            "cumulative_time_s": record.cumulative_time_s,
        }
        rounds_log.append(entry)
        write_tracker()

    factors = aco.compile(reduce_to=cfg.sddaco.reduce_to, on_round=on_round)
    logging.info(
        f"SddACO compilation done: {len(factors)} factor(s) remaining, "
        f"tracker saved to {tracker_path}"
    )
    if rounds_log:
        last_round = rounds_log[-1]
        pipeline_summary = {
            "pipeline/num_factors": last_round["remaining_factors"],
            "pipeline/log_mc_estimate": last_round["log_mc_estimate"],
            "pipeline/compile_time": last_round["cumulative_time_s"],
            "pipeline/num_rounds": len(rounds_log) - 1,
        }
    logging.info(f"Pipeline summary: {pipeline_summary}")

    # Build a single batched KLay torch module covering every factor as a separate root.
    klay_module = build_klay_module(factors, device)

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

        run_tag = f"sddaco_{cfg.sddaco.matchmaking}_r{cfg.sddaco.reduce_to}"
        wandb_config = OmegaConf.to_container(cfg, resolve=True)
        wandb_config["pipeline_summary"] = pipeline_summary
        loggers.append(
            WandBLogger(
                project=cfg.wandb.project or f"visudo_classification_sddaco{cfg.N}",
                entity=cfg.wandb.entity,
                name=cfg.wandb.name or run_tag,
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
            klay_module,
            device,
            optimizer,
            loggers,
            phase="train",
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
                klay_module,
                device,
                optimizer,
                loggers,
                phase=eval_phase,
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
