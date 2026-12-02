"""MNISTAdd — SDD baseline (knowledge compilation), mirroring ``experiments/mnistmul/main_sddaco.py``.

The CNF encoding (``cnf.build_cnf``) is compiled into a **single** SDD (an exact circuit)
and evaluated with KLay as a batched differentiable log-WMC. Two quantities come out of
the circuit each step:

* **loss** — the conditional log-WMC with the true sum digits as evidence: the input
  digits get the network softmax, the ``y_k`` get one-hot labels, the carries are
  marginalized. Maximizing it maximizes ``p(correct sum | images)``. Same objective as
  ``main_apricot``'s ``loss_fn``.
* **prediction** — the per-digit marginals ``p(Y_k | images)``, obtained in a *single*
  backward pass: with every ``y_k`` weighted 1 (marginalized),
  ``d log WMC / d log p(lit)`` is exactly the posterior probability of that literal.

Compilation folds the clauses one at a time into a single node (``sequential``) over a
vtree built from the program's chain order (``cnf.literal_order``). Both choices matter:
MNISTMul needed a solved order to compile at all, and here the chain order is known a
priori, so no solver call is needed.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import time
import uuid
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

from baselines.sddaco import SddFactor
from experiments.mnistadd.cnf import build_cnf, literal_order
from experiments.mnistadd.data import get_datasets
from experiments.mnistadd.programs import a_varname, b_varname, y_varname
from experiments.mnistadd.train_common import make_optimizer, run_epoch
from experiments.utils.loggers import ConsoleLogger, MetricsLogger
from experiments.visudo.classification.mnist_net import MNIST_Net

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")


def compile_sequential(spec, var_order: list[int], budget_s: float | None = None):
    """Conjoin every clause into a single SDD, incrementally.

    Incremental conjunction lets each new clause be absorbed by unit propagation and
    structure sharing, instead of merging two already-large circuits (the bottom-up
    pairwise tree ``SddACO`` uses, which is far slower on this clause family). Dynamic
    vtree minimization is disabled: we already choose a good vtree up front.

    Returns ``(factors, info)`` with a single ``SddFactor`` covering the whole program.
    """
    from pysdd.sdd import SddManager, Vtree

    t0 = time.time()
    vtree = Vtree(var_count=spec.nb_vars, var_order=var_order, vtree_type="balanced")
    mgr = SddManager.from_vtree(vtree)
    mgr.auto_gc_and_minimize_off()
    node = mgr.true()
    for i, clause in enumerate(spec.clauses):
        lits = [mgr.literal(x) for x in clause]
        disj = lits[0]
        for lit in lits[1:]:
            disj = disj | lit
        node = node & disj
        if budget_s is not None and time.time() - t0 > budget_s:
            raise TimeoutError(
                f"sequential SDD compile exceeded {budget_s}s at clause "
                f"{i + 1}/{len(spec.clauses)} (size={node.size()})"
            )
    return [SddFactor(sdd=node, vars=frozenset(range(1, spec.nb_vars + 1)))], {
        "strategy": "sequential",
        "compile_time": round(time.time() - t0, 2),
        "sdd_size": node.size(),
        "n_factors": 1,
    }


def build_klay_module(factors: list[SddFactor], device: torch.device) -> Callable:
    """Compile the SDD factors into one batched KLay module (one root per factor)."""
    circuit = klay.Circuit()
    for f in factors:
        circuit.add_sdd(f.sdd)
    module = circuit.to_torch_module(semiring="log").to(device)
    return torch.vmap(module)


def make_marginal_fn(
    klay_module: Callable, spec, N: int, eps: float
) -> Callable[[dict[str, torch.Tensor]], torch.Tensor]:
    """Return a ``marginal_fn`` compatible with ``train_common.run_epoch``."""
    y_slices = [spec.var_slice(y_varname(k)) for k in range(N + 1)]

    def marginal_fn(named_probs: dict[str, torch.Tensor]) -> torch.Tensor:
        any_v = next(iter(named_probs.values()))
        B, device = any_v.shape[0], any_v.device
        # Log-space weights. Negative literals keep weight 1 (log 0) throughout, so with
        # the exactly-one constraints the WMC is exactly `prod_v p_v(value_v)` summed over
        # models — the same quantity the tensor program computes (see `cnf.py`). Only the
        # input blocks carry real probabilities; the y_k stay free (weight 1 on both
        # polarities) so the gradient below is the posterior over each output digit.
        log_p_true = torch.zeros(B, spec.nb_vars, device=device)
        log_p_false = torch.zeros(B, spec.nb_vars, device=device)
        for i in range(N):
            for name in (a_varname(i), b_varname(i)):
                lo, hi = spec.var_slice(name)
                log_p_true[:, lo:hi] = named_probs[name].clamp(min=eps, max=1.0).log()
        # marginals via autograd: d log WMC / d log p(lit) == p(lit | evidence)
        lpt = log_p_true.detach().requires_grad_(True)
        with torch.enable_grad():
            log_wmc = klay_module(lpt, log_p_false.detach()).sum(-1)
            (grad,) = torch.autograd.grad(log_wmc.sum(), lpt)
        per_digit = []
        for lo, hi in y_slices:
            g = grad[:, lo:hi].clamp(min=0)
            per_digit.append(g / g.sum(-1, keepdim=True).clamp(min=eps))
        marg = torch.stack(per_digit, dim=1)  # (B, N+1, 10)
        return marg.clamp(min=eps).log()

    return marginal_fn


def make_loss_fn(klay_module: Callable, spec, N: int, eps: float):
    """Conditional log-WMC with the true sum digits as evidence."""

    def loss_fn(probs: torch.Tensor, y_digits: torch.Tensor) -> torch.Tensor:
        B, device = probs.shape[0], probs.device
        # Same convention as marginal_fn: negative literals keep weight 1 (log 0) and the
        # carries keep weight 1 on both polarities, so they are summed out; the inputs
        # carry the softmax and the y_k are pinned to the one-hot label. The WMC is then
        # exactly p(correct sum | images) — identical to main_apricot's `loss_fn`.
        cols: list[tuple[int, int]] = []
        blocks: list[torch.Tensor] = []
        for i in range(N):
            cols.append(spec.var_slice(a_varname(i)))
            blocks.append(probs[:, i, :])
        for i in range(N):
            cols.append(spec.var_slice(b_varname(i)))
            blocks.append(probs[:, N + i, :])
        onehot = torch.nn.functional.one_hot(y_digits, 10).to(probs.dtype)
        for k in range(N + 1):
            cols.append(spec.var_slice(y_varname(k)))
            blocks.append(onehot[:, k, :])
        log_t = torch.zeros(B, spec.nb_vars, device=device)
        log_f = torch.zeros(B, spec.nb_vars, device=device)
        for (lo, hi), blk in zip(cols, blocks):
            idx = torch.arange(lo, hi, device=device)
            log_t = log_t.index_copy(1, idx, blk.clamp(min=eps, max=1.0).log())
        log_wmc = klay_module(log_t, log_f).sum(-1)
        return -log_wmc.mean()

    return loss_fn


@hydra.main(
    config_path=os.path.join(os.path.dirname(__file__), "..", "..", "confs"),
    config_name="mnistadd_sddaco",
)
def main(cfg: DictConfig):
    N = int(cfg.N)
    device = torch.device(cfg.device)
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))

    cwd = get_original_cwd()
    # A relative `results_dir` must be resolved against the ORIGINAL cwd: hydra chdirs
    # into outputs/<date>/<time>/, so leaving it relative silently buries the results
    # there instead of the project root (main_apricot/main_fuzzy already do this).
    cfg_results_dir = cfg.get("results_dir", None)
    if cfg_results_dir is None:
        results_dir = Path(cwd) / "mnistadd_sddaco_results" / (
            datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
    else:
        results_dir = Path(cfg_results_dir)
        if not results_dir.is_absolute():
            results_dir = Path(cwd) / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Saving results to {results_dir}")

    # --- CNF + SDD compilation -------------------------------------------
    spec = build_cnf(N)
    cnf_path = Path(cwd) / "data" / "mnistadd" / f"add_{N}.cnf"
    cnf_path.parent.mkdir(parents=True, exist_ok=True)
    spec.write_dimacs(str(cnf_path))
    logging.info(f"N={N}: nb_vars={spec.nb_vars} nb_clauses={len(spec.clauses)}")

    factors, cinfo = compile_sequential(
        spec, literal_order(spec), budget_s=cfg.sddaco.get("compile_budget_s", None)
    )
    pipeline_summary = {
        "pipeline/strategy": cinfo["strategy"],
        "pipeline/nb_vars": spec.nb_vars,
        "pipeline/nb_clauses": len(spec.clauses),
        "pipeline/num_factors": len(factors),
        "pipeline/sdd_size": cinfo["sdd_size"],
        "pipeline/compile_time": cinfo["compile_time"],
        "pipeline/log_mc_exact": 2 * N * math.log(10),
    }
    logging.info(
        f"Compiled in {cinfo['compile_time']:.1f}s -> {len(factors)} factor(s), "
        f"size={cinfo['sdd_size']}"
    )
    with open(results_dir / "compile.json", "w") as f:
        json.dump({"summary": pipeline_summary}, f, indent=2)

    klay_module = build_klay_module(factors, device)
    eps = float(cfg.eps)
    marginal_fn = make_marginal_fn(klay_module, spec, N, eps)
    loss_fn = make_loss_fn(klay_module, spec, N, eps)

    # --- data / model -----------------------------------------------------
    data_root = str(cfg.data_root)
    if not Path(data_root).is_absolute():
        data_root = str(Path(cwd) / data_root)
    train_ds, test_ds = get_datasets(N, root=data_root, seed=int(cfg.get("data_seed", 0)))
    train_loader = DataLoader(train_ds, cfg.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, cfg.batch_size_test, shuffle=False)

    loggers: list[MetricsLogger] = [ConsoleLogger()]
    if cfg.use_wandb:
        from experiments.utils.loggers import WandBLogger

        wandb_config = OmegaConf.to_container(cfg, resolve=True)
        wandb_config["pipeline_summary"] = pipeline_summary
        loggers.append(WandBLogger(
            project=cfg.wandb.project or f"mnistadd_sddaco_N{N}",
            entity=cfg.wandb.entity,
            name=cfg.wandb.name or f"sddaco_N{N}",
            config=wandb_config,
        ))
    for logger in loggers:
        logger.log_metrics(pipeline_summary)

    model = MNIST_Net(N=10).to(device)
    optimizer, scheduler = make_optimizer(model, cfg)
    epoch_results: list[dict[str, float]] = []
    for epoch in range(int(cfg.epochs)):
        _, train_log = run_epoch(
            train_loader, epoch, model, marginal_fn, device, optimizer, loggers,
            phase="train", N=N, latent_domains={}, eps=eps, to_train=True,
            external_loss_fn=loss_fn,
        )
        for logger in loggers:
            logger.log_metrics(train_log)
        do_eval = ((epoch + 1) % int(cfg.test_every_n_epochs) == 0) or (epoch == int(cfg.epochs) - 1)
        if do_eval:
            _, eval_log = run_epoch(
                test_loader, epoch, model, marginal_fn, device, optimizer, loggers,
                phase="test", N=N, latent_domains={}, eps=eps, to_train=False,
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
    logging.info(f"Saved results to {results_dir}")


if __name__ == "__main__":
    main()
