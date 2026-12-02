"""MNISTAdd — apricot method.

The conjunction of the ``N+1`` column clauses is compiled into ``reduce_to`` rounded TT
factors. Per output digit, ``p(Y_k | images)`` is the joint marginal: all carries (and the
other output digits) are marginalized *jointly* via a single weighted TT inner product
keeping ``y_k`` — the semantics the fuzzy baseline only approximates (see ``README.md``).

The ordering solver is bypassed: ``programs.fixed_var_order`` lays the variables out along
the carry chain, which makes every clause's scope contiguous and every bond of the
compiled conjunction carry no more than one carry bit. Compilation is therefore cheap and
essentially exact at any modest ``rmax``, even at ``N=15``.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
import uuid
from datetime import datetime
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.utils import get_original_cwd, instantiate
from omegaconf import DictConfig, OmegaConf
from symtt.inner_products import prebroadcast_for_inner, weighted_inner, weighted_inner_loss
from torch.utils.data import DataLoader

from apricot import ProductPipeline
from apricot.configs import (
    OpConfig,
    PartitioningConfig,
    ProductAPRICOTConfig,
    TreeMultiplierConfig,
)
from apricot.utils.nn import clipped_log
from experiments.mnistadd.data import get_datasets
from experiments.mnistadd.programs import (
    carry_varnames,
    fixed_var_order,
    get_factors,
    y_varname,
)
from experiments.mnistadd.programs import (
    latent_domains as program_latent_domains,
)
from experiments.mnistadd.train_common import (
    build_named_probs,
    make_optimizer,
    run_epoch,
)
from experiments.utils.apricot_cache import compile_or_load_cached
from experiments.utils.loggers import ConsoleLogger, MetricsLogger
from experiments.visudo.classification.mnist_net import MNIST_Net

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")


@hydra.main(
    config_path=os.path.join(os.path.dirname(__file__), "..", "..", "confs"),
    config_name="mnistadd",
)
def main(cfg: DictConfig):
    N = int(cfg.N)
    device = torch.device(cfg.device)
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))

    cfg_results_dir = cfg.get("results_dir", None)
    if cfg_results_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        results_dir = Path(get_original_cwd()) / "mnistadd_apricot_results" / timestamp
    else:
        results_dir = Path(cfg_results_dir)
        if not results_dir.is_absolute():
            results_dir = Path(get_original_cwd()) / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Saving results to {results_dir}")

    # Compile the joint program into a TT.
    mult_cfg: TreeMultiplierConfig = instantiate(cfg.product_apricot.tree_mult)
    apricot_cfg: ProductAPRICOTConfig = instantiate(cfg.product_apricot.product_apricot)
    partitioning_cfg: PartitioningConfig = instantiate(cfg.product_apricot.partitioning)
    op_config: OpConfig = instantiate(cfg.product_apricot.op_config)

    factors = get_factors(N)
    latent_domains = program_latent_domains(N)
    # The program is a chain, so we know the best order — no need to call the solver.
    var_order = fixed_var_order(N) if bool(cfg.get("fixed_var_order", True)) else None
    # Eager elimination: every carry occurs in exactly two clauses and is read out with
    # uniform weight, so it can be summed out as soon as those two are multiplied
    # (distributive law) instead of riding along as a TT mode. That collapses the program
    # to ONE factor over the 3N+1 digit modes; the ranks are unchanged (still 20 at N=15,
    # still exact) because a cut only ever has to carry the carry bit either way, and
    # inference gets ~2x cheaper. Requires `fixed_var_order`: with the solver's order (or
    # the default front-move for eliminated variables) the ranks inflate 4x instead.
    eliminate_names = carry_varnames(N) if bool(cfg.get("eliminate_carries", False)) else None
    if eliminate_names and var_order is None:
        raise ValueError("eliminate_carries requires fixed_var_order=true")
    pipeline = ProductPipeline(
        mult_cfg=mult_cfg,
        apricot_cfg=apricot_cfg,
        partitioning_cfg=partitioning_cfg,
        op_config=op_config,
    )
    cache_dir_cfg = cfg.get("apricot_cache_dir", None)
    if cache_dir_cfg is None:
        cache_dir = None
    else:
        cache_dir = Path(cache_dir_cfg)
        if not cache_dir.is_absolute():
            cache_dir = Path(get_original_cwd()) / cache_dir
    result, cache_hit = compile_or_load_cached(
        pipeline=pipeline,
        factors=factors,
        factors_id=f"mnistadd_N{N}",
        device=device,
        seed=int(cfg.seed),
        cache_dir=cache_dir,
        record_multiplication_details=True,
        tracker_path=str(results_dir / "mult_tracker.json"),
        var_order=var_order,
        eliminate_names=eliminate_names,
        contraction=str(cfg.get("contraction", "tree")),
    )
    apricot_module = result.apricot_module
    logging.info(
        f"Compiled {len(factors)} factors -> {len(apricot_module.tt_factors)} TT factors "
        f"(cache_hit={cache_hit}, compile_time={result.compile_time:.2f}s)"
    )

    # Reseed for training so repeated runs differ after the (deterministic) compile —
    # inherited from MNISTMul. Set `reseed_after_compile=false` to keep `seed` in full
    # control, e.g. to give apricot, sdd and fuzzy the identical network initialization.
    if bool(cfg.get("reseed_after_compile", True)):
        torch.manual_seed(time.time_ns() % (2**32 - 1))

    # APRICOT has collapsed the program to `reduce_to` rounded TT factors, so contracting all
    # of them jointly is cheap. Pre-broadcast once, reuse every step.
    prepared, inner_var_order = prebroadcast_for_inner(
        apricot_module.tt_factors, apricot_module.var_order
    )
    eps = float(cfg.eps)
    # How to turn the WMC (mantissa m, log-scale s) into a log for the loss:
    #   "clipped_log" — apricot.utils.nn.clipped_log, clamps the *value* to [log eps, 0]
    #   "logclamp"    — torch.log(m.clamp(min=eps)) + s, the visudo/classification form.
    apricot_loss = str(cfg.get("apricot_loss", "clipped_log"))

    # How to get the N+1 per-digit marginals out of the compiled TT:
    #   "scan"     — one weighted inner product per digit, keeping y_k. Simple, but it is
    #                N+1 separate contractions of a (3N+1)-mode TT per batch: 607 s/epoch
    #                at N=100, which dominates everything else in the step.
    #   "autograd" — ONE contraction plus one backward pass. The WMC is multilinear in
    #                each variable's weight vector, so with y_k fed all-ones
    #                `WMC = sum_v p_{y_k}(v) M_k(v)` and hence `d WMC / d p_{y_k}(v)` is
    #                exactly the unnormalized marginal M_k(v) — all N+1 of them at once.
    #                This is the same identity the SDD baseline uses on its circuit.
    marginal_mode = str(cfg.get("marginal_mode", "autograd"))

    def _marginals_scan(named_probs: dict[str, torch.Tensor]) -> torch.Tensor:
        log_ps = []
        for k in range(N + 1):
            m, s = weighted_inner(
                prepared,
                named_probs,
                inner_var_order,
                keep_names=[y_varname(k)],
                skip_broadcast=True,
            )  # (B, 10)
            log_unnorm = m.clamp(min=eps).log() + s
            log_ps.append(torch.log_softmax(log_unnorm, dim=-1))
        return torch.stack(log_ps, dim=1)  # (B, N+1, 10)

    def _marginals_autograd(named_probs: dict[str, torch.Tensor]) -> torch.Tensor:
        named = dict(named_probs)
        ys = []
        for k in range(N + 1):
            v = named_probs[y_varname(k)].detach().clone().requires_grad_(True)
            named[y_varname(k)] = v
            ys.append(v)
        with torch.enable_grad():
            m, s = weighted_inner_loss(prepared, named, inner_var_order, skip_broadcast=True)
            log_wmc = m.clamp(min=eps).log() + s  # (B,)
            grads = torch.autograd.grad(log_wmc.sum(), ys)
        marg = torch.stack(grads, dim=1).clamp(min=0)  # (B, N+1, 10), unnormalized
        marg = marg / marg.sum(-1, keepdim=True).clamp(min=eps)
        return marg.clamp(min=eps).log()

    def marginal_fn(named_probs: dict[str, torch.Tensor]) -> torch.Tensor:
        if marginal_mode == "scan":
            return _marginals_scan(named_probs)
        return _marginals_autograd(named_probs)

    def loss_fn(probs: torch.Tensor, y_digits: torch.Tensor) -> torch.Tensor:
        """Conditional log-WMC with the true sum digits as evidence (the SDD loss).

        Inputs carry the network softmax; the ``y_k`` are pinned to their one-hot labels;
        the carries are marginalized. The joint WMC is then exactly
        ``p(correct sum | images)`` and we maximize its log — the same objective SDD
        trains on, so the two are compared on equal footing.
        """
        named = build_named_probs(probs, N, latent_domains)
        onehot = torch.nn.functional.one_hot(y_digits, 10).to(probs.dtype)  # (B, N+1, 10)
        for k in range(N + 1):
            named[y_varname(k)] = onehot[:, k, :]
        m, s = weighted_inner_loss(prepared, named, inner_var_order, skip_broadcast=True)
        if apricot_loss == "logclamp":
            return -(torch.log(m.clamp(min=eps)) + s).mean()
        return -clipped_log(m, s).mean()

    data_root = str(cfg.data_root)
    if not Path(data_root).is_absolute():
        data_root = str(Path(get_original_cwd()) / data_root)
    train_ds, test_ds = get_datasets(N, root=data_root, seed=int(cfg.get("data_seed", 0)))
    train_loader = DataLoader(train_ds, cfg.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, cfg.batch_size_test, shuffle=False)

    logging.info(cfg)
    loggers: list[MetricsLogger] = [ConsoleLogger()]
    if cfg.use_wandb:
        from experiments.utils.loggers import WandBLogger

        loggers.append(
            WandBLogger(
                project=cfg.wandb.project or f"mnistadd_apricot_N{N}",
                entity=cfg.wandb.entity,
                name=cfg.wandb.name or f"apricot_N{N}",
                config=OmegaConf.to_container(cfg, resolve=True),
            )
        )

    model = MNIST_Net(N=10).to(device)
    optimizer, scheduler = make_optimizer(model, cfg)
    epoch_results: list[dict[str, float]] = []
    for epoch in range(int(cfg.epochs)):
        _, train_log = run_epoch(
            train_loader, epoch, model, marginal_fn, device, optimizer, loggers,
            phase="train", N=N, latent_domains=latent_domains, eps=eps, to_train=True,
            external_loss_fn=loss_fn,
        )
        for logger in loggers:
            logger.log_metrics(train_log)
        do_eval = ((epoch + 1) % int(cfg.test_every_n_epochs) == 0) or (epoch == int(cfg.epochs) - 1)
        if do_eval:
            _, eval_log = run_epoch(
                test_loader, epoch, model, marginal_fn, device, optimizer, loggers,
                phase="test", N=N, latent_domains=latent_domains, eps=eps, to_train=False,
                external_loss_fn=loss_fn,
            )
            for logger in loggers:
                logger.log_metrics(eval_log)
            epoch_results.append({**train_log, **eval_log})
        else:
            epoch_results.append(train_log)
        if scheduler is not None:
            scheduler.step()

    with open(results_dir / "training_results.json", "w") as f:
        json.dump(epoch_results, f, indent=2)
    logging.info(f"Saved per-epoch training results to {results_dir / 'training_results.json'}")


if __name__ == "__main__":
    main()
