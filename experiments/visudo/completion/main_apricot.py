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
from apricot.utils import clipped_log
from experiments.utils.apricot_cache import compile_or_load_cached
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


PairedMatcher = Callable[[list[SymTT], list[str]], list[list[SymTT]]]


def compute_fuzzy_wmc(
    named_probs: dict[str, torch.Tensor],
    prepared_pairs: list[tuple[list[SymTT], list[str]]],
) -> torch.Tensor:
    """Average per-batch log-WMC over all factor pairs.

    Kept as a top-level function so it can be wrapped with `torch.compile` from `main`.
    """
    all_wmc = []
    for pair, pair_var_order in prepared_pairs:
        wmc_mantissa, wmc_log_scale = weighted_inner_loss(
            pair, named_probs, var_order=pair_var_order, skip_broadcast=True
        )
        all_wmc.append(clipped_log(wmc_mantissa, wmc_log_scale))
    return torch.stack(all_wmc, dim=0).mean(dim=0)


def run_epoch(
    dataloader: DataLoader,
    epoch: int,
    model: MNISTSudokuSolver,
    prepared_pairs: list[tuple[list[SymTT], list[str]]],
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    loggers: list[MetricsLogger],
    phase: str,
    loss_fn: Callable[
        [dict[str, torch.Tensor], list[tuple[list[SymTT], list[str]]]], torch.Tensor
    ] = compute_fuzzy_wmc,
    to_train: bool = True,
    N: int = 9,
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
            # APRICOT reasoning
            # The queried cells are the ones that are not MNIST inputs.
            # For them, we have one-hot targets y.
            # We compute the conditional WMC with evidence y for the queried cells.
            # For batching, this is easier done by setting the "probs" for the queried cells to y
            # (one-hot), only using the models softmax outputs for the MNIST input cells.
            # We must maximize this quantity, which is the probability of the correct completions
            # under the model's predicted distributions for the input cells.
            probs = logits.softmax(-1)
            merged_probs = torch.where(is_input.unsqueeze(-1).bool(), probs, y)
            named_probs = {
                cell_to_varname(rowcol_to_cell(r, c)): merged_probs[:, r, c, :]
                for r in range(N)
                for c in range(N)
            }
            # The per-pair loop is wrapped in `loss_fn` so it can be `torch.compile`-d once
            # in `main`; the WMC mantissa carries sign + log_scale, which we fold into the
            # loss via `clipped_log` (with gradients living in the clipped regions).
            fuzzy_wmc = loss_fn(named_probs, prepared_pairs)  # (batch_size,)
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
    config_name="visudo_completion",
)
def main(cfg: DictConfig):

    device = torch.device(cfg.device)
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))
    torch.backends.cudnn.deterministic = True
    # opt_einsum's Python path is incompatible with Dynamo + dynamic shapes
    # (it does `operands.pop(int)` with what becomes a SymNodeVariable). Since L2R is already
    # optimal for our TT contractions, skipping path search costs nothing.

    # Resolve results directory
    cfg_results_dir = cfg.get("results_dir", None)
    if cfg_results_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        results_dir = Path(get_original_cwd()) / "visudo_completion_results" / timestamp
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

    # Summarize pipeline hyperparameters from the compile result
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

    # Optionally compile the per-step loss to fuse the per-pair Python loop and amortize
    # kernel-launch overhead. `dynamic=True` keeps batch-size flexibility for the
    # potentially-smaller last batch of an epoch. Off by default because the first
    # compile pass is slow; flip on for production runs.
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

        rank = cfg.product_apricot.product_apricot.rmax
        factors_tag = f"{len(apricot_module.tt_factors)}"
        if cfg.free_inner:
            factors_tag += "/2"
        wandb_config = OmegaConf.to_container(cfg, resolve=True)
        wandb_config["pipeline_summary"] = pipeline_summary
        loggers.append(
            WandBLogger(
                project=cfg.wandb.project or f"visudo_completion{cfg.N}",
                entity=cfg.wandb.entity,
                name=cfg.wandb.name or f"{factors_tag}_{rank}",
                config=wandb_config,
            )
        )
    for logger in loggers:
        logger.log_metrics(pipeline_summary)

    # Re-seed so weight init depends only on `cfg.seed`: compilation may consume RNG, and
    # it is skipped entirely on a cache hit.
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))

    # Initialize model
    model = MNISTSudokuSolver(boardSz=cfg.N).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    epoch_results: list[dict[str, float]] = []
    for epoch in range(cfg.epochs):
        train_step_losses, train_cum_metrics = run_epoch(
            train_loader,
            epoch,
            model,
            prepared_pairs,
            device,
            optimizer,
            loggers,
            phase="train",
            loss_fn=loss_fn,
            to_train=True,
            N=cfg.N,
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
            prepared_pairs,
            device,
            optimizer,
            loggers,
            phase="test",
            loss_fn=loss_fn,
            to_train=False,
            N=cfg.N,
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
