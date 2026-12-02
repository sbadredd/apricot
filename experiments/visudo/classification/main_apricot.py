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
from hydra.utils import get_original_cwd, instantiate
from omegaconf import DictConfig, OmegaConf
from symtt.inner_products import prebroadcast_for_inner, weighted_inner_loss
from symtt.symbolic import SymTT
from torch.utils.data import DataLoader
from tqdm import tqdm

from apricot import ProductPipeline
from apricot.configs import (
    OpConfig,
    PartitioningConfig,
    ProductAPRICOTConfig,
    TreeMultiplierConfig,
)
from experiments.utils.apricot_cache import compile_or_load_cached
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


def compute_fuzzy_log_wmc(
    named_probs: dict[str, torch.Tensor],
    prepared_pairs: list[tuple[list[SymTT], list[str]]],
    eps: float,
) -> torch.Tensor:
    """Per-batch log of the fuzzy WMC under the product semantics.

    The fuzzy WMC is the product of per-pair WMCs, so its log is the sum of per-pair
    log WMCs. Each pair contributes ``clipped_log(m, s, eps)`` (floor at ``log(eps)``,
    ceiling at 0), and the per-pair logs are to be summed. Returns a tensor of shape
    ``(batch,factors)``. Top-level so it can be wrapped with `torch.compile` from `main`.
    """
    log_pairs = []
    for pair, pair_var_order in prepared_pairs:
        m, s = weighted_inner_loss(
            pair, named_probs, var_order=pair_var_order, skip_broadcast=True
        )
        # log_pairs.append(clipped_log(m, s, eps))
        log_pairs.append(torch.log(m.clamp(min=eps)) + s)
    return torch.stack(log_pairs, dim=-1)


def run_epoch(
    dataloader: DataLoader,
    epoch: int,
    model: MNIST_Net,
    prepared_pairs: list[tuple[list[SymTT], list[str]]],
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    loggers: list[MetricsLogger],
    phase: str,
    log_wmc_fn: Callable[
        [dict[str, torch.Tensor], list[tuple[list[SymTT], list[str]]], float],
        torch.Tensor,
    ],
    eps: float,
    constraint_pairs: torch.Tensor,
    to_train: bool = True,
    N: int = 9,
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
            # log of the fuzzy WMC = sum over pairs of log per-pair WMC.
            log_p = log_wmc_fn(named_probs, prepared_pairs, eps)  # (B,F)
            # TODO: Add negatives
            log_p = log_p.sum(dim=-1)  # (B,)
            loss = -(label * log_p).mean()
            # log(1 - WMC) via clipped_log1m on (mantissa=1, log_scale=log_p):
            # safe both when WMC ≈ 1 (clips to log(eps)) and when WMC ≈ 0 (≈ log(1-eps)).
            # log1m_p = clipped_log1m(torch.ones_like(log_p), log_p, eps)
            # loss = -(label * log_p + (1.0 - label) * log1m_p).mean()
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
            # Compare in log-space — `log_p` can be very negative for many-pair sudokus,
            # which would underflow to 0 in float32 if we exp'd first.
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
    config_name="visudo_classification",
)
def main(cfg: DictConfig):

    device = torch.device(cfg.device)
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))
    torch.backends.cudnn.deterministic = True

    # Resolve results directory
    cfg_results_dir = cfg.get("results_dir", None)
    if cfg_results_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        results_dir = Path(get_original_cwd()) / "visudo_classification_results" / timestamp
    else:
        results_dir = Path(cfg_results_dir)
        if not results_dir.is_absolute():
            results_dir = Path(get_original_cwd()) / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Saving results to {results_dir}")

    # APRICOT compilation
    mult_cfg: TreeMultiplierConfig = instantiate(cfg.product_apricot.tree_mult)
    apricot_cfg: ProductAPRICOTConfig = instantiate(cfg.product_apricot.product_apricot)
    partitioning_cfg: PartitioningConfig = instantiate(cfg.product_apricot.partitioning)
    op_config: OpConfig = instantiate(cfg.product_apricot.op_config)

    factors = get_constraints_factors(cfg.N)
    pipeline = ProductPipeline(
        mult_cfg=mult_cfg,
        apricot_cfg=apricot_cfg,
        partitioning_cfg=partitioning_cfg,
        op_config=op_config,
    )
    tracker_path = str(results_dir / "mult_tracker.json")
    cache_dir_cfg = cfg.get("apricot_cache_dir", None)
    if cache_dir_cfg is None:
        cache_dir = None
    else:
        cache_dir = Path(cache_dir_cfg)
        if not cache_dir.is_absolute():
            cache_dir = Path(get_original_cwd()) / cache_dir
    # The compiled circuit is a property of the program, not of the training run, so a
    # seed sweep can share one compilation. `apricot_compile_seed` pins the seed that keys
    # the APRICOT cache (and the partitioner); when null it falls back to `cfg.seed`.
    compile_seed_cfg = cfg.get("apricot_compile_seed", None)
    compile_seed = int(cfg.seed) if compile_seed_cfg is None else int(compile_seed_cfg)
    result, cache_hit = compile_or_load_cached(
        pipeline=pipeline,
        factors=factors,
        factors_id=f"visudo_constraints_N{int(cfg.N)}",
        device=device,
        seed=compile_seed,
        cache_dir=cache_dir,
        record_multiplication_details=True,
        tracker_path=tracker_path,
    )
    apricot_module = result.apricot_module

    # Re-seed for the learning process: compilation may consume RNG, and it is skipped
    # entirely on a cache hit, so weight init must be pinned to `cfg.seed` here. (This
    # used to draw from the wall clock to make repeated runs differ; a seed sweep varies
    # `cfg.seed` instead, which keeps each run reproducible.)
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))
    torch.backends.cudnn.deterministic = False

    tracker_rounds = apricot_module.multiplier.recorder._tracker["rounds"]
    round_counts: dict[str, int] = defaultdict(int)
    round_io: dict[str, dict[str, int]] = {}
    for r in tracker_rounds:
        rt = r["round_type"]
        method = r.get("method")
        key = rt if rt in ("initial", "exact") else (method or rt)
        round_counts[key] += 1
        if key not in round_io:
            round_io[key] = {
                "first_n_factors_in": r["n_factors_in"],
                "last_n_factors_out": r["n_factors_out"],
            }
        else:
            round_io[key]["last_n_factors_out"] = r["n_factors_out"]
    pipeline_summary: dict[str, float] = {
        "pipeline/num_partitions": result.metrics["num_partitions"],
        "pipeline/rmax_init": result.metrics["rmax_init"],
        "pipeline/compile_time": result.compile_time,
        "pipeline/cache_hit": float(cache_hit),
    }
    for key, count in round_counts.items():
        pipeline_summary[f"pipeline/rounds/{key}/count"] = count
        pipeline_summary[f"pipeline/rounds/{key}/first_n_factors_in"] = round_io[key][
            "first_n_factors_in"
        ]
        pipeline_summary[f"pipeline/rounds/{key}/last_n_factors_out"] = round_io[key][
            "last_n_factors_out"
        ]
    logging.info(f"Pipeline summary: {pipeline_summary}")
    if cfg.free_inner:
        factor_pairs = apricot_module.multiplier.get_paired_matches(
            apricot_module.tt_factors, apricot_module.var_order
        )
    else:
        factor_pairs = [[f] for f in apricot_module.tt_factors]
    prepared_pairs = [prebroadcast_for_inner(pair, apricot_module.var_order) for pair in factor_pairs]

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

        rank = cfg.product_apricot.product_apricot.rmax
        factors_tag = f"{len(apricot_module.tt_factors)}"
        if cfg.free_inner:
            factors_tag += "/2"
        wandb_config = OmegaConf.to_container(cfg, resolve=True)
        wandb_config["pipeline_summary"] = pipeline_summary
        loggers.append(
            WandBLogger(
                project=cfg.wandb.project or f"visudo_classification{cfg.N}",
                entity=cfg.wandb.entity,
                name=cfg.wandb.name or f"{factors_tag}_{rank}",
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
            prepared_pairs,
            device,
            optimizer,
            loggers,
            phase="train",
            log_wmc_fn=log_wmc_fn,
            eps=float(cfg.eps),
            constraint_pairs=constraint_pairs,
            to_train=True,
            N=cfg.N,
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
                prepared_pairs,
                device,
                optimizer,
                loggers,
                phase=eval_phase,
                log_wmc_fn=log_wmc_fn,
                eps=float(cfg.eps),
                constraint_pairs=constraint_pairs,
                to_train=False,
                N=cfg.N,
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
