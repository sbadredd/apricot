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
from experiments.visudo.completion.data import get_datasets
from experiments.visudo.completion.eval import compute_structured_metrics
from experiments.visudo.completion.sudoku_solver import solve_sudoku
from experiments.visudo.completion.visudo_net import MNISTSudokuSolver

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(name)s - %(message)s",
)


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
    logits: torch.Tensor,
    is_input: torch.Tensor,
    y: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build batched log-probabilities for the binary literals of the sudoku CNF.

    Mirrors the APRICOT setup: input cells use the NN softmax, target cells are
    conditioned on the one-hot ground truth. Variable order matches the CNF
    encoding ``var_id = r*N*N + c*N + (v+1)`` (1-indexed).

    Args:
        logits: (batch, N, N, N) class logits.
        is_input: (batch, N, N) bool mask, True for concept (NN) cells.
        y: (batch, N, N, N) one-hot ground-truth labels.
        eps: clamp probs to ``[eps, 1-eps]`` to keep the log finite for one-hot cells.

    Returns:
        ``(log_p_true, log_p_false)``, each of shape ``(batch, N**3)``.
    """
    nn_probs = logits.softmax(-1)  # (batch, N, N, N)
    is_input_b = is_input.unsqueeze(-1).bool()
    probs = torch.where(is_input_b, nn_probs, y.to(nn_probs.dtype))  # (batch, N, N, N)
    p_true = probs.clamp(min=eps, max=1.0 - eps)
    log_p_true = p_true.log().flatten(start_dim=1)  # (batch, N**3)
    log_p_false = (1.0 - p_true).log().flatten(start_dim=1)  # (batch, N**3)
    return log_p_true, log_p_false


def run_epoch(
    dataloader: DataLoader,
    epoch: int,
    model: MNISTSudokuSolver,
    klay_module: Callable,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    loggers: list[MetricsLogger],
    phase: str,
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
            # SDD-based semantic loss: a single batched call evaluates the log-WMC of
            # every compiled factor. Input (concept) cells use the NN softmax;
            # target cells are conditioned on the one-hot ground-truth label.
            log_p_true, log_p_false = build_log_lit_probs(
                logits, is_input, y, eps=prob_eps
            )  # each (batch, N**3)
            log_wmc_per_factor = klay_module(log_p_true, log_p_false)  # (batch, n_factors)
            fuzzy_log_wmc = log_wmc_per_factor.mean(dim=-1)  # (batch,)
            loss = -fuzzy_log_wmc.mean()
            step_losses.append((-fuzzy_log_wmc).detach().cpu())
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
                avg_max_prob = logits.softmax(-1).max(-1).values.mean().item()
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
    return step_losses, cum_metrics


@hydra.main(
    config_path=os.path.join(os.path.dirname(__file__), "..", "..", "..", "confs"),
    config_name="visudo_completion_sddaco",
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
        results_dir = Path(get_original_cwd()) / "visudo_completion_sddaco_results" / timestamp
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
    tracker_dir = os.path.join(cwd, cfg.sddaco.tracker_dir, f"N{cfg.N}_completion")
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

        run_tag = f"sddaco_{cfg.sddaco.matchmaking}_r{cfg.sddaco.reduce_to}"
        wandb_config = OmegaConf.to_container(cfg, resolve=True)
        wandb_config["pipeline_summary"] = pipeline_summary
        loggers.append(
            WandBLogger(
                project=cfg.wandb.project or f"visudo_completion_sddaco{cfg.N}",
                entity=cfg.wandb.entity,
                name=cfg.wandb.name or run_tag,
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
            klay_module,
            device,
            optimizer,
            loggers,
            phase="train",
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
            klay_module,
            device,
            optimizer,
            loggers,
            phase="test",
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
