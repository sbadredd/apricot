"""MNISTMul — SDD baseline (knowledge compilation), mirroring
``experiments/visudo/completion/main_sddaco.py``.

The CNF encoding of the chosen program (``cnf.build_cnf``) is compiled with ``SddACO``
down to ``reduce_to`` factors (default 1 = *the whole program*, i.e. an exact circuit),
then evaluated with KLay as a batched differentiable log-WMC.

Two quantities come out of the circuit each step:

* **loss** — the conditional log-WMC with the true output digits as evidence, exactly as
  in the visudo script: the input digits get the network softmax, the ``y_k`` get one-hot
  labels, everything else is marginalized. Maximizing it maximizes the probability that
  the network's digit distribution produces the correct product.
* **prediction** — the per-digit marginals ``p(Y_k | images)``, obtained in a *single*
  backward pass: with every ``y_k`` weighted 1 (marginalized),
  ``d log WMC / d log p(lit)`` is exactly the posterior probability of that literal. No
  need for ``10 * 2N`` separate circuit evaluations.

Because ``SddACO`` builds its manager with a default vtree over the declaration order —
which is pathological here (the same CNF that compiles in ~20s with a locality-aware
order did not finish in 22 minutes with the naive one) — we swap in a manager built from
``solved_literal_order_for``. See ``README_cnf.md``.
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

from baselines.sdd import CNF
from baselines.sddaco import RoundRecord, SddACO, SddFactor
from experiments.mnistmul.cnf import build_cnf, solved_literal_order_for
from experiments.mnistmul.data import get_datasets
from experiments.mnistmul.programs import a_varname, b_varname, y_varname
from experiments.mnistmul.train_common import run_epoch
from experiments.utils.loggers import ConsoleLogger, MetricsLogger
from experiments.visudo.classification.mnist_net import MNIST_Net

logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(name)s - %(message)s")


class OrderedSddACO(SddACO):
    """``SddACO`` with an explicit vtree variable order and static vtree.

    Two deviations from the stock manager, both necessary here:

    * **variable order** — the default declaration order is pathological for this CNF
      (the same formula that compiles in ~20s with a locality-aware order had not
      finished after 22 minutes with the naive one). See ``README_cnf.md``.
    * **``auto_gc_and_minimize_off()``** — with dynamic vtree minimization enabled a
      single conjunction in a late round took ~24s; disabling it makes the whole
      ``N=1`` compile finish in well under a second. We already choose a good vtree
      up front, so dynamic re-minimization only costs time.
    """

    def __init__(self, cnf: CNF, var_order: list[int] | None = None,
                 auto_minimize: bool = False, **kwargs):
        super().__init__(cnf, **kwargs)
        if var_order is not None:
            from pysdd.sdd import SddManager, Vtree

            vtree = Vtree(
                var_count=cnf.nb_vars, var_order=var_order, vtree_type="balanced"
            )
            self.manager = SddManager.from_vtree(vtree)
        if not auto_minimize:
            self.manager.auto_gc_and_minimize_off()


def compile_sequential(spec, var_order, budget_s: float | None = None):
    """Conjoin every clause into a single SDD, incrementally.

    ``SddACO``'s bottom-up *pairwise tree* strategy builds large intermediate SDDs and is
    far slower on this family: at ``N=1`` a single late-round conjunction took ~24s (even
    with dynamic minimization off), whereas folding the clauses one at a time into a
    single node compiles the same CNF in ~0.1s, and the ``N=2`` ``latent`` CNF in
    ~20s. Incremental conjunction lets each new clause be absorbed by unit propagation
    and structure sharing, instead of merging two already-large circuits.

    Returns ``(factors, info)`` with a single ``SddFactor`` covering the whole program.
    """
    from pysdd.sdd import SddManager, Vtree

    from baselines.sddaco import SddFactor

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
                f"{i + 1}/{len(spec.clauses)} (size={node.size()})")
    return [SddFactor(sdd=node, vars=frozenset(range(1, spec.nb_vars + 1)))], {
        "strategy": "sequential",
        "compile_time": round(time.time() - t0, 2),
        "sdd_size": node.size(),
        "n_factors": 1,
    }


def compile_sdd(spec, program: str, strategy: str = "sequential", reduce_to: int = 1,
                seed: int = 0, budget_s: float | None = None,
                matchmaking: str = "shared_vars", exact_matching: bool = False,
                on_round=None):
    """Compile ``spec`` into SDD factors with the chosen strategy."""
    import tempfile


    var_order = solved_literal_order_for(spec, program)
    if strategy == "sequential":
        return compile_sequential(spec, var_order, budget_s=budget_s)
    with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False) as fh:
        fh.write(spec.to_dimacs())
        path = fh.name
    cnf = CNF.from_dimacs(path)
    t0 = time.time()
    aco = OrderedSddACO(cnf=cnf, var_order=var_order, matchmaking=matchmaking,
                        exact_matching=exact_matching, seed=seed)
    factors = aco.compile(reduce_to=reduce_to, on_round=on_round)
    return factors, {
        "strategy": "aco",
        "compile_time": round(time.time() - t0, 2),
        "sdd_size": sum(f.sdd.size() for f in factors),
        "n_factors": len(factors),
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
    """Return a ``marginal_fn`` compatible with ``train_common.run_epoch``.

    ``run_epoch`` hands us ``named_probs`` (inputs = softmax, latents/outputs = ones); we
    translate that into CNF literal weights, evaluate the circuit with every ``y_k`` free,
    and read the per-digit marginals off the gradient of the log-WMC.
    """
    y_slices = [spec.var_slice(y_varname(k)) for k in range(2 * N)]

    def marginal_fn(named_probs: dict[str, torch.Tensor]) -> torch.Tensor:
        any_v = next(iter(named_probs.values()))
        B, device = any_v.shape[0], any_v.device
        # Log-space weights, default 0 == weight 1 on BOTH polarities: that is what
        # marginalizes a latent — and negative literals keep weight 1 *everywhere*, so
        # that under the exactly-one constraints a model weighs exactly
        # prod_v p_v(value_v), the same WMC as the tensor program (see cnf.py and the
        # CNF weighting note in experiments/mnistadd/README.md; weighting negatives
        # 1-p computes a different quantity and breaks the marginal identity below).
        # Only the positive input literals carry real probabilities; y_k stays free so
        # the gradient below is the posterior over each output digit.
        log_p_true = torch.zeros(B, spec.nb_vars, device=device)
        log_p_false = torch.zeros(B, spec.nb_vars, device=device)
        for i in range(N):
            for name, vec in ((a_varname(i), named_probs[a_varname(i)]),
                              (b_varname(i), named_probs[b_varname(i)])):
                lo, hi = spec.var_slice(name)
                log_p_true[:, lo:hi] = vec.clamp(min=eps, max=1.0 - eps).log()
        # marginals via autograd: d log WMC / d log p(lit) == p(lit | evidence)
        lpt = log_p_true.detach().requires_grad_(True)
        with torch.enable_grad():
            log_wmc = klay_module(lpt, log_p_false.detach()).sum(-1)
            (grad,) = torch.autograd.grad(log_wmc.sum(), lpt)
        per_digit = []
        for lo, hi in y_slices:
            g = grad[:, lo:hi].clamp(min=0)
            per_digit.append(g / g.sum(-1, keepdim=True).clamp(min=eps))
        marg = torch.stack(per_digit, dim=1)  # (B, 2N, 10)
        # The circuit is evaluated under no_grad for metrics; the *loss* path below keeps
        # gradients, so returning log-probs here is only used for reporting/prediction.
        return marg.clamp(min=eps).log()

    return marginal_fn


def make_loss_fn(klay_module: Callable, spec, N: int, eps: float):
    """Conditional log-WMC with the true output digits as evidence (the visudo loss)."""

    def loss_fn(probs: torch.Tensor, y_digits: torch.Tensor) -> torch.Tensor:
        B, device = probs.shape[0], probs.device
        # Same convention as marginal_fn: weight 1 on every negative literal and on
        # both polarities of the latents (log 0), so a model weighs
        # prod_v p_v(value_v); inputs carry the softmax; the y_k are pinned to the
        # one-hot label, making the WMC exactly p(correct product | images).
        cols: list[tuple[int, int]] = []
        blocks_t: list[torch.Tensor] = []
        for i in range(N):
            cols.append(spec.var_slice(a_varname(i)))
            blocks_t.append(probs[:, i, :])
        for i in range(N):
            cols.append(spec.var_slice(b_varname(i)))
            blocks_t.append(probs[:, N + i, :])
        onehot = torch.nn.functional.one_hot(y_digits, 10).to(probs.dtype)
        for k in range(2 * N):
            cols.append(spec.var_slice(y_varname(k)))
            blocks_t.append(onehot[:, k, :])
        log_t = torch.zeros(B, spec.nb_vars, device=device)
        log_f = torch.zeros(B, spec.nb_vars, device=device)
        for (lo, hi), blk in zip(cols, blocks_t):
            p = blk.clamp(min=eps, max=1.0 - eps)
            log_t = log_t.index_copy(1, torch.arange(lo, hi, device=device), p.log())
        log_wmc = klay_module(log_t, log_f).sum(-1)
        return -log_wmc.mean()

    return loss_fn


@hydra.main(
    config_path=os.path.join(os.path.dirname(__file__), "..", "..", "confs"),
    config_name="mnistmul_sddaco",
)
def main(cfg: DictConfig):
    N = int(cfg.N)
    device = torch.device(cfg.device)
    torch.manual_seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    random.seed(int(cfg.seed))
    program = str(cfg.get("program", "latent"))

    cwd = get_original_cwd()
    results_dir = Path(cfg.get("results_dir") or
                       Path(cwd) / "mnistmul_sddaco_results" /
                       (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]))
    results_dir.mkdir(parents=True, exist_ok=True)
    logging.info(f"Saving results to {results_dir}")

    # --- CNF + SDD compilation -------------------------------------------
    spec = build_cnf(N, program)
    cnf_path = Path(cwd) / "data" / "mnistmul" / f"{program}_{N}.cnf"
    cnf_path.parent.mkdir(parents=True, exist_ok=True)
    spec.write_dimacs(str(cnf_path))
    cnf = CNF.from_dimacs(str(cnf_path))
    logging.info(
        f"program={program} N={N}: nb_vars={cnf.nb_vars} nb_clauses={cnf.nb_clauses()}"
    )

    rounds_log: list[dict] = []

    def on_round(record: RoundRecord) -> None:
        rounds_log.append({
            "round": record.round,
            "remaining_factors": record.remaining_factors,
            "log_mc_estimate": record.log_mc_estimate,
            "round_time_s": record.round_time_s,
            "cumulative_time_s": record.cumulative_time_s,
        })
        logging.info(
            f"round {record.round}: {record.remaining_factors} factors, "
            f"t={record.cumulative_time_s:.1f}s"
        )

    factors, cinfo = compile_sdd(
        spec, program,
        strategy=str(cfg.sddaco.get("strategy", "sequential")),
        reduce_to=int(cfg.sddaco.reduce_to),
        seed=int(cfg.seed),
        budget_s=cfg.sddaco.get("compile_budget_s", None),
        matchmaking=cfg.sddaco.matchmaking,
        exact_matching=cfg.sddaco.exact_matching,
        on_round=on_round,
    )
    compile_time = cinfo["compile_time"]
    sdd_size = cinfo["sdd_size"]
    log_mc = rounds_log[-1]["log_mc_estimate"] if rounds_log else float("nan")
    pipeline_summary = {
        "pipeline/program": program,
        "pipeline/strategy": cinfo["strategy"],
        "pipeline/nb_vars": cnf.nb_vars,
        "pipeline/nb_clauses": cnf.nb_clauses(),
        "pipeline/num_factors": len(factors),
        "pipeline/sdd_size": sdd_size,
        "pipeline/compile_time": compile_time,
        "pipeline/log_mc_estimate": log_mc,
        "pipeline/log_mc_exact": 2 * N * math.log(10),
    }
    logging.info(f"Compiled in {compile_time:.1f}s -> {len(factors)} factor(s), size={sdd_size}")
    with open(results_dir / "compile.json", "w") as f:
        json.dump({"summary": pipeline_summary, "rounds": rounds_log}, f, indent=2)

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
            project=cfg.wandb.project or f"mnistmul_sddaco_N{N}",
            entity=cfg.wandb.entity,
            name=cfg.wandb.name or f"sddaco_{program}_N{N}",
            config=wandb_config,
        ))
    for logger in loggers:
        logger.log_metrics(pipeline_summary)

    model = MNIST_Net().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    epoch_results = []
    for epoch in range(int(cfg.epochs)):
        for phase, loader, to_train in (("train", train_loader, True),
                                        ("test", test_loader, False)):
            _, log = run_epoch(
                loader, epoch, model, marginal_fn, device, optimizer, loggers,
                phase=phase, to_train=to_train, N=N,
                latent_domains={}, eps=eps, external_loss_fn=loss_fn,
            )
            epoch_results.append(log)
    with open(results_dir / "training_results.json", "w") as f:
        json.dump(epoch_results, f, indent=2)
    logging.info(f"Saved results to {results_dir}")


if __name__ == "__main__":
    main()
