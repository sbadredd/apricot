"""MNISTMul — fuzzy (per-factor) baseline.

Per output digit, the marginal ``p(Y_k | images)`` is computed from that digit's single
clause factor, marginalizing its adjacent carries locally and renormalizing over the 10
classes. This severs the carry chain and is biased (see ``README.md``, option 1); it is
the intended weak baseline against which apricot's exact joint marginalization is compared.

By default the loss is the *product* of the per-clause WMCs with the true product digits
as evidence — the fuzzy reading of exactly the objective apricot/SDD maximize, so all three
are compared on the same quantity. ``fuzzy_loss=marginal_ce`` restores the per-digit
cross-entropy this script used originally.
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

from experiments.mnistmul.data import get_datasets
from experiments.mnistmul.programs import (
    dense_program_log_wmc,
    fuzzy_output_marginals,
    y_varname,
)
from experiments.mnistmul.train_common import (
    build_named_probs,
    run_epoch,
    select_program,
)
from experiments.utils.loggers import ConsoleLogger, MetricsLogger
from experiments.visudo.classification.mnist_net import MNIST_Net

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")


@hydra.main(
    config_path=os.path.join(os.path.dirname(__file__), "..", "..", "confs"),
    config_name="mnistmul_fuzzy",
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
        results_dir = Path(get_original_cwd()) / "mnistmul_fuzzy_results" / timestamp
    else:
        results_dir = Path(cfg_results_dir)
        if not results_dir.is_absolute():
            results_dir = Path(get_original_cwd()) / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Saving results to {results_dir}")

    # Move the constraint truth tables onto the training device once (reused every step).
    program = str(cfg.get("program", "carry"))
    factors, latent_domains, _ = select_program(N, program)
    factors = [f.to(device) for f in factors]
    eps = float(cfg.eps)

    def marginal_fn(named_probs: dict[str, torch.Tensor]) -> torch.Tensor:
        p = fuzzy_output_marginals(factors, named_probs, N, eps=eps)  # (B, 2N, 10)
        return p.clamp(min=eps).log()

    # Which objective the baseline trains on:
    #   product_wmc — log of the PRODUCT of per-clause WMCs with the true product digits
    #     as evidence. This is the fuzzy (product-t-norm) reading of exactly the objective
    #     `main_apricot` and `main_sddaco` maximize, so the three methods differ only in how
    #     the shared latents (the carries, and for the refined programs P_ij/S_k) are
    #     marginalized — which is the comparison we want to make.
    #   marginal_ce — per-digit cross-entropy of the renormalized per-factor marginals.
    #     What this script used before; kept because it is the only variant that still
    #     gives an informative signal when the program has few clauses per digit.
    fuzzy_loss = str(cfg.get("fuzzy_loss", "product_wmc"))
    if fuzzy_loss not in ("product_wmc", "marginal_ce"):
        raise ValueError(f"fuzzy_loss must be product_wmc or marginal_ce, got {fuzzy_loss!r}")

    def loss_fn(probs: torch.Tensor, y_digits: torch.Tensor) -> torch.Tensor:
        named = build_named_probs(probs, N, latent_domains)
        onehot = torch.nn.functional.one_hot(y_digits, 10).to(probs.dtype)  # (B, 2N, 10)
        for k in range(2 * N):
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
                project=cfg.wandb.project or f"mnistmul_fuzzy_N{N}",
                entity=cfg.wandb.entity,
                name=cfg.wandb.name or f"fuzzy_N{N}",
                config=OmegaConf.to_container(cfg, resolve=True),
            )
        )

    model = MNIST_Net(N=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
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

    with open(results_dir / "training_results.json", "w") as f:
        json.dump(epoch_results, f, indent=2)
    logging.info(f"Saved per-epoch training results to {results_dir / 'training_results.json'}")


if __name__ == "__main__":
    main()
