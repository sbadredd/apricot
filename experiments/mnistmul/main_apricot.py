"""MNISTMul — apricot (exact joint) method.

The full conjunction of clause factors is compiled into a low-rank TT. Per output digit,
``p(Y_k | images)`` is the exact joint marginal: all carries (and the other output digits)
are marginalized *jointly* via a single weighted TT inner product keeping ``y_k``. This is
the correct semantics the fuzzy baseline only approximates (see ``README.md``).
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
from experiments.mnistmul.data import get_datasets
from experiments.mnistmul.programs import y_varname
from experiments.mnistmul.train_common import (
    build_named_probs,
    fixed_var_order,
    run_epoch,
    select_program,
)
from experiments.utils.apricot_cache import compile_or_load_cached
from experiments.utils.loggers import ConsoleLogger, MetricsLogger
from experiments.visudo.classification.mnist_net import MNIST_Net

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")


@hydra.main(
    config_path=os.path.join(os.path.dirname(__file__), "..", "..", "confs"),
    config_name="mnistmul",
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
        results_dir = Path(get_original_cwd()) / "mnistmul_apricot_results" / timestamp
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

    program = str(cfg.get("program", "carry"))
    factors, latent_domains, program_tag = select_program(N, program)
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
    # Eager elimination: sum out the latents that occur in exactly two factors right
    # after the initial TT-SVD, so they never enter the multiplication tree's rounding.
    # Only variables read out with uniform weight are eligible — i.e. every latent
    # except the queried output digits y_k (see `build_named_probs`).
    eliminate_names = None
    eliminate_carries = bool(cfg.get("eliminate_carries", False))
    if bool(cfg.get("eager_elimination", False)):
        # The sum/product latents (s*, p*) each touch exactly two factors and shrink the
        # scope when summed out. Carries are eligible too -- they are read out with
        # uniform weight like any other latent -- but they chain consecutive positions
        # together, so eliminating them collapses the program towards a single factor
        # over the inputs and outputs. Measured free on a MNISTMul N=2 ablation
        # (logmc_err 0.0041 -> 0.0048, K 2 -> 1, peak 3.85 -> 3.48 GiB) *provided* the
        # solver's order is used, so that `mult.py` front-moves the eliminated variables.
        eliminate_names = [n for n in latent_domains
                           if n.startswith("s") or n.startswith("p")]
        if eliminate_carries:
            eliminate_names += [n for n in latent_domains if n.startswith("c")]
        logging.info(f"Eager elimination candidates: {eliminate_names}")
    # An explicit order is a directive to `apricot.mult`: it then skips the front-move. That
    # is what MNISTAdd wants (its ranks are far below rmax, so contiguity is all that
    # matters), but MNISTMul is truncation-limited and the front-move is what keeps
    # `hround_eliminate` accurate -- a hand-built chain order costs 0.0041 -> 0.2836
    # logmc_err at N=2. So leave the order to the solver unless explicitly asked.
    var_order = None
    if bool(cfg.get("fixed_var_order", False)):
        var_order = fixed_var_order(N, program, latent_domains)
        logging.info(f"Fixed variable order ({len(var_order)} vars): {var_order}")
    if eliminate_carries and not eliminate_names:
        raise ValueError("eliminate_carries requires eager_elimination=true")
    result, cache_hit = compile_or_load_cached(
        pipeline=pipeline,
        factors=factors,
        factors_id=f"mnistmul_{program_tag}_N{N}",
        device=device,
        seed=int(cfg.seed),
        cache_dir=cache_dir,
        record_multiplication_details=True,
        tracker_path=str(results_dir / "mult_tracker.json"),
        eliminate_names=eliminate_names,
        var_order=var_order,
        contraction=str(cfg.get("contraction", "tree")),
    )
    apricot_module = result.apricot_module
    logging.info(
        f"Compiled {len(factors)} factors -> {len(apricot_module.tt_factors)} TT factors "
        f"(cache_hit={cache_hit}, compile_time={result.compile_time:.2f}s)"
    )

    # Reseed for training so runs differ after the (deterministic) compile. Set
    # `+reseed_after_compile=false` to keep `seed` in full control of the run
    # (same convention as experiments/mnistadd/main_apricot.py).
    if bool(cfg.get("reseed_after_compile", True)):
        seed = time.time_ns() % (2**32 - 1)
        torch.manual_seed(seed)

    # APRICOT has collapsed the program to `reduce_to` rounded TT factors (default 2), so
    # contracting all of them jointly is cheap. Pre-broadcast once, reuse every step.
    # The per-digit marginal p(Y_k | inputs) is the joint contraction of the reduced factor
    # set keeping y_k; it is exact only in the limit of large ranks and otherwise a
    # controlled (rmax_init/rmax) approximation — that trade-off is the whole point of APRICOT.
    prepared, var_order = prebroadcast_for_inner(apricot_module.tt_factors, apricot_module.var_order)
    eps = float(cfg.eps)
    # How to turn the WMC (mantissa m, log-scale s) into a log for the loss:
    #   "clipped_log" — apricot.utils.nn.clipped_log, clamps the *value* to [log eps, 0]
    #   "logclamp"    — torch.log(m.clamp(min=eps)) + s, the visudo/classification form
    #                   (works in log space directly; clamp has a clean 0-gradient floor).
    apricot_loss = str(cfg.get("apricot_loss", "clipped_log"))

    def marginal_fn(named_probs: dict[str, torch.Tensor]) -> torch.Tensor:
        log_ps = []
        for k in range(2 * N):
            m, s = weighted_inner(
                prepared,
                named_probs,
                var_order,
                keep_names=[y_varname(k)],
                skip_broadcast=True,
            )  # (B, 10)
            log_unnorm = m.clamp(min=eps).log() + s
            log_ps.append(torch.log_softmax(log_unnorm, dim=-1))
        return torch.stack(log_ps, dim=1)  # (B, 2N, 10)

    def loss_fn(probs: torch.Tensor, y_digits: torch.Tensor) -> torch.Tensor:
        """Conditional log-WMC with the true output digits as evidence (the visudo/SDD loss).

        Inputs carry the network softmax; the ``y_k`` are pinned to their one-hot labels;
        every latent (carries and, for the ``latent`` program, ``P_ij``/``S_k``) is marginalized
        (all-ones). The joint WMC of the reduced TT factors is then exactly
        ``p(correct product | images)``, and we maximize its log. This is the same
        objective SDD trains on — so apricot and sdd are compared on equal footing, not a
        per-digit cross-entropy proxy.
        """
        named = build_named_probs(probs, N, latent_domains)
        onehot = torch.nn.functional.one_hot(y_digits, 10).to(probs.dtype)  # (B, 2N, 10)
        for k in range(2 * N):
            named[y_varname(k)] = onehot[:, k, :]
        m, s = weighted_inner_loss(prepared, named, var_order, skip_broadcast=True)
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
                project=cfg.wandb.project or f"mnistmul_apricot_N{N}",
                entity=cfg.wandb.entity,
                name=cfg.wandb.name or f"apricot_N{N}",
                config=OmegaConf.to_container(cfg, resolve=True),
            )
        )

    model = MNIST_Net(N=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    # Opt-in so existing results stay reproducible; `none` is the historical behaviour.
    scheduler = None
    sched_name = str(cfg.get("scheduler", "none"))
    if sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(cfg.epochs)
        )
        logging.info(f"Cosine LR schedule over {int(cfg.epochs)} epochs from lr={cfg.lr}.")
    elif sched_name != "none":
        raise ValueError(f"unknown scheduler {sched_name!r} (expected 'cosine' or 'none')")
    epoch_results: list[dict[str, float]] = []
    for epoch in range(int(cfg.epochs)):
        _, train_log = run_epoch(
            train_loader, epoch, model, marginal_fn, device, optimizer, loggers,
            phase="train", N=N, latent_domains=latent_domains, eps=eps, to_train=True,
            external_loss_fn=loss_fn,
        )
        for logger in loggers:
            logger.log_metrics(train_log)
        if scheduler is not None:
            scheduler.step()
            train_log["lr"] = scheduler.get_last_lr()[0]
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

    with open(results_dir / "training_results.json", "w") as f:
        json.dump(epoch_results, f, indent=2)
    logging.info(f"Saved per-epoch training results to {results_dir / 'training_results.json'}")


if __name__ == "__main__":
    main()
