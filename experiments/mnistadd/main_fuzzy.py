"""MNISTAdd — fuzzy (per-factor) baseline.

Per output digit, ``p(Y_k | images)`` comes from that digit's single clause factor, with
the adjacent carries marginalized locally and the result renormalized over the 10 classes.
This severs the carry chain and is biased (see ``README.md``); it is the weak baseline
against which apricot's and SDD's joint marginalization is compared.

By default the loss is the *product* of the per-clause WMCs with the true sum digits as
evidence — the fuzzy reading of exactly the objective apricot/SDD maximize, so the three
methods differ only in how the carries are marginalized. ``fuzzy_loss=marginal_ce``
switches to the per-digit cross-entropy used in MNISTMul.
"""

from __future__ import annotations

import json
import logging
import os
import random
import uuid
from datetime import datetime
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from experiments.mnistadd.data import get_datasets
from experiments.mnistadd.programs import (
    dense_program_log_wmc,
    fuzzy_output_marginals,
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
from experiments.utils.loggers import ConsoleLogger, MetricsLogger
from experiments.visudo.classification.mnist_net import MNIST_Net

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")


@hydra.main(
    config_path=os.path.join(os.path.dirname(__file__), "..", "..", "confs"),
    config_name="mnistadd_fuzzy",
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
        results_dir = Path(get_original_cwd()) / "mnistadd_fuzzy_results" / timestamp
    else:
        results_dir = Path(cfg_results_dir)
        if not results_dir.is_absolute():
            results_dir = Path(get_original_cwd()) / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Saving results to {results_dir}")

    # Move the constraint truth tables onto the training device once (reused every step).
    factors = [f.to(device) for f in get_factors(N)]
    latent_domains = program_latent_domains(N)
    eps = float(cfg.eps)

    def marginal_fn(named_probs: dict[str, torch.Tensor]) -> torch.Tensor:
        p = fuzzy_output_marginals(factors, named_probs, N, eps=eps)  # (B, N+1, 10)
        return p.clamp(min=eps).log()

    # Which objective the baseline trains on:
    #   product_wmc — log of the PRODUCT of per-clause WMCs with the true sum digits as
    #     evidence. This is the fuzzy (product-t-norm) reading of the *same* objective
    #     apricot and sdd maximize, so all three differ only in how the carries are
    #     marginalized — which is the comparison we want to make.
    #   marginal_ce — per-digit cross-entropy of the renormalized per-factor marginals
    #     (the MNISTMul setup; reproduce it with `fuzzy_loss=marginal_ce`).
    fuzzy_loss = str(cfg.get("fuzzy_loss", "product_wmc"))
    if fuzzy_loss not in ("product_wmc", "marginal_ce"):
        raise ValueError(f"fuzzy_loss must be product_wmc or marginal_ce, got {fuzzy_loss!r}")

    def loss_fn(probs: torch.Tensor, y_digits: torch.Tensor) -> torch.Tensor:
        named = build_named_probs(probs, N, latent_domains)
        onehot = torch.nn.functional.one_hot(y_digits, 10).to(probs.dtype)  # (B, N+1, 10)
        for k in range(N + 1):
            named[y_varname(k)] = onehot[:, k, :]
        return -dense_program_log_wmc(factors, named, eps=eps).mean()

    external_loss_fn = loss_fn if fuzzy_loss == "product_wmc" else None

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
                project=cfg.wandb.project or f"mnistadd_fuzzy_N{N}",
                entity=cfg.wandb.entity,
                name=cfg.wandb.name or f"fuzzy_N{N}",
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
            external_loss_fn=external_loss_fn,
        )
        for logger in loggers:
            logger.log_metrics(train_log)
        do_eval = ((epoch + 1) % int(cfg.test_every_n_epochs) == 0) or (epoch == int(cfg.epochs) - 1)
        if do_eval:
            _, eval_log = run_epoch(
                test_loader, epoch, model, marginal_fn, device, optimizer, loggers,
                phase="test", N=N, latent_domains=latent_domains, eps=eps, to_train=False,
                external_loss_fn=external_loss_fn,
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
