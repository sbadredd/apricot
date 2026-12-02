"""MNISTMul — model-count / program accuracy of each compilation method (no training).

For one ``(program, N, method)`` this measures how faithfully the compiled artefact
reproduces the *exact* semantics of the program, independently of any learning:

* ``logmc_err``  — ``|log MC_method - log MC_exact|``, with ``MC_exact = 10^(2N)``
  (every input pair has exactly one model, see ``cnf.py``).
* ``digit_acc`` / ``number_acc`` — argmax accuracy of the per-digit marginals
  ``p(Y_k | images)`` under *confident* (one-hot) inputs, against the true product
  digits. This is the quantity that decides whether training can work at all: a method
  whose marginals are wrong here is training against noise.
* ``ce`` — cross-entropy of the true digit under those marginals.

Methods
-------
``fuzzy`` product of per-factor WMCs (no compilation)
``apricot``  TT compilation to ``reduce_to`` factors, contracted exactly by inner product
``sdd``   SddACO compilation of the CNF to a single circuit (exact by construction)

Usage::

    python -m experiments.mnistmul.eval_mc --N 2 --program latent --method apricot \\
        --rmax 512 --rmax_init 512 --device cuda:0
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import os
import time

import torch

logging.disable(logging.INFO)

CONF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "confs")


def sample_inputs(N: int, n: int, seed: int = 0) -> list[tuple[int, ...]]:
    combos = list(itertools.product(range(10), repeat=2 * N))
    if len(combos) <= n:
        return combos
    g = torch.Generator().manual_seed(seed)
    return [combos[i] for i in torch.randperm(len(combos), generator=g)[:n].tolist()]


def wmc_weight_dims(N: int) -> list[tuple[str, int]]:
    """Canonical (name, dim) order of the WMC-weighted variables — inputs then outputs.

    Auxiliary latents (carries, ``P_ij``, running sums) stay marginalized; see
    ``experiments/utils/wmc_bench.py`` for the shared protocol. Same seed across
    methods => same draws, so the per-method ``wmc_log`` lists emitted in MCRESULT
    are directly comparable (``sdd`` is the exact reference where it compiles).
    """
    from experiments.mnistmul.programs import a_varname, b_varname, y_varname

    dims = [(a_varname(i), 10) for i in range(N)]
    dims += [(b_varname(i), 10) for i in range(N)]
    dims += [(y_varname(k), 10) for k in range(2 * N)]
    return dims


def _metrics(marg: torch.Tensor, truth: torch.Tensor) -> dict:
    """Argmax / number accuracy and CE of the true digits under ``marg`` (B, 2N, 10)."""
    pred = marg.argmax(-1)
    return {
        "digit_acc": round((pred == truth).float().mean().item(), 4),
        "number_acc": round((pred == truth).all(-1).float().mean().item(), 4),
        "ce": round(-torch.log(marg.gather(-1, truth.unsqueeze(-1)).clamp(min=1e-12))
                    .mean().item(), 4),
    }


def run_fuzzy(N, program, probs, device, **_):
    from experiments.mnistmul.programs import fuzzy_output_marginals
    from experiments.mnistmul.train_common import build_named_probs, select_program

    factors, lat, _ = select_program(N, program)
    factors = [f.to(device) for f in factors]
    named = build_named_probs(probs, N, lat)
    marg = fuzzy_output_marginals(factors, named, N)
    # Fuzzy model count, same definition as `apricot.fuzzy.xfuzzy_mc`: treat the factors as
    # independent, i.e. multiply each one's *satisfying fraction* over its own scope and
    # scale by the total number of worlds. Exact only when the factors share no variable;
    # here they do, so this is the independence approximation the fuzzy baseline makes.
    all_dims: dict[str, int] = {}
    for f in factors:
        for n in f.names:
            all_dims.setdefault(n, f.dim_of_name(n))
    log_mc = sum(math.log(d) for d in all_dims.values())
    for f in factors:
        n_models = float(f.marginalize())
        n_worlds = 1.0
        for n in f.names:
            n_worlds *= f.dim_of_name(n)
        log_mc += math.log(max(n_models, 1e-300)) - math.log(n_worlds)
    info = {"n_factors": len(factors), "log_mc": log_mc}
    # WMC fidelity draws: product of per-factor WMCs under the sampled weights
    from experiments.mnistmul.programs import dense_program_log_wmc
    from experiments.utils.wmc_bench import sample_dirichlet_weights

    weights = sample_dirichlet_weights(wmc_weight_dims(N))
    K = next(iter(weights.values())).shape[0]
    wnamed = {n: torch.ones(K, d, device=device) for n, d in all_dims.items()}
    for n, w in weights.items():
        wnamed[n] = w.to(device=device, dtype=torch.float32)
    info["wmc_log"] = [round(float(v), 8)
                       for v in dense_program_log_wmc(factors, wnamed, eps=1e-300)]
    return marg, info


def run_apricot(N, program, probs, device, reduce_to=2, rmax=512, rmax_init=512,
             num_partitions=None, eager=False, elim_carries=False, fixed_order=False,
             contraction="tree", **_):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from symtt.inner_products import prebroadcast_for_inner, weighted_inner

    from apricot import ProductPipeline
    from experiments.mnistmul.programs import y_varname
    from experiments.mnistmul.train_common import (
        build_named_probs,
        fixed_var_order,
        select_program,
    )

    factors, lat, _ = select_program(N, program)
    n_in = len(factors)
    factors = [f.to(device) for f in factors]
    overrides = [
        f"product_apricot.product_apricot.rmax_init={rmax_init}",
        f"product_apricot.product_apricot.rmax={rmax}",
        f"product_apricot.product_apricot.reduce_to={reduce_to}"]
    if num_partitions is not None:
        overrides.append(f"product_apricot.partitioning.num_partitions={num_partitions}")
    with initialize_config_dir(config_dir=CONF_DIR, version_base=None):
        cfg = compose(config_name="mnistmul", overrides=overrides)
    pipe = ProductPipeline(
        mult_cfg=instantiate(cfg.product_apricot.tree_mult),
        apricot_cfg=instantiate(cfg.product_apricot.product_apricot),
        partitioning_cfg=instantiate(cfg.product_apricot.partitioning),
        op_config=instantiate(cfg.product_apricot.op_config))
    t0 = time.time()
    elim = None
    if eager:
        elim = [n for n in lat if n.startswith("s") or n.startswith("p")]
        if elim_carries:
            # Carries chain consecutive positions, so they merge the program towards one
            # factor; only affordable with the fixed order that keeps each carry adjacent
            # to its two clauses (an explicit order also suppresses mult.py's front-move).
            elim += [n for n in lat if n.startswith("c")]
    vorder = fixed_var_order(N, program, lat) if fixed_order else None
    res = pipe.compile(factors, device=device, seed=0, record_multiplication_details=False,
                       eliminate_names=elim, var_order=vorder, contraction=contraction)
    tm = res.apricot_module
    tm.tt_factors = [f.to(device) for f in tm.tt_factors]
    compile_time = time.time() - t0
    # reduce_to factors, contracted EXACTLY by a single inner product (no fuzzy step)
    prep, vo = prebroadcast_for_inner(tm.tt_factors, tm.var_order)
    named = build_named_probs(probs, N, lat)
    marg = []
    for k in range(2 * N):
        m, s = weighted_inner(prep, named, vo, keep_names=[y_varname(k)],
                                  skip_broadcast=True)
        marg.append(torch.softmax(m.clamp(min=1e-12).log() + s, -1))
    # model count: all variables free (weight 1)
    all_dims = {**lat, **{f"a{i}": 10 for i in range(N)}, **{f"b{i}": 10 for i in range(N)}}
    ones = {n: torch.ones(1, d, device=device) for n, d in all_dims.items()}
    m, s = weighted_inner(prep, ones, vo, keep_names=[], skip_broadcast=True)
    log_mc = (m.clamp(min=1e-300).log() + s).item()
    # WMC fidelity draws
    from experiments.utils.wmc_bench import sample_dirichlet_weights

    weights = sample_dirichlet_weights(wmc_weight_dims(N))
    K = next(iter(weights.values())).shape[0]
    wnamed = {n: torch.ones(K, d, device=device) for n, d in all_dims.items()}
    for n, w in weights.items():
        wnamed[n] = w.to(device=device, dtype=torch.float32)
    mw, sw = weighted_inner(prep, wnamed, vo, keep_names=[], skip_broadcast=True)
    wmc_log = [round(float(v), 8) for v in (mw.clamp(min=1e-300).log() + sw)]
    return torch.stack(marg, 1), {
        "wmc_log": wmc_log,
        "n_factors_in": n_in, "K_out": len(tm.tt_factors),
        "compile_time": round(compile_time, 2), "log_mc": log_mc,
        "tag": f"{n_in} -[SVD R={rmax_init}]-> -[{max(0, n_in - len(tm.tt_factors))}x {contraction}({rmax})]-> {len(tm.tt_factors)}",
    }


def run_sdd(N, program, probs, device, reduce_to=1, strategy="sequential",
            budget_s=1800.0, **_):
    import klay

    from experiments.mnistmul.cnf import build_cnf
    from experiments.mnistmul.main_sddaco import compile_sdd
    from experiments.mnistmul.programs import a_varname, b_varname, y_varname

    spec = build_cnf(N, program)
    factors, cinfo = compile_sdd(spec, program, strategy=strategy, reduce_to=reduce_to,
                                 budget_s=budget_s)
    compile_time = cinfo["compile_time"]
    circuit = klay.Circuit()
    for f in factors:
        circuit.add_sdd(f.sdd)
    module = torch.vmap(circuit.to_torch_module(semiring="log").to(device))

    B = probs.shape[0]
    p_true = torch.ones(B, spec.nb_vars, device=device)
    for i in range(N):
        lo, hi = spec.var_slice(a_varname(i))
        p_true[:, lo:hi] = probs[:, i, :]
        lo, hi = spec.var_slice(b_varname(i))
        p_true[:, lo:hi] = probs[:, N + i, :]
    p_true = p_true.clamp(min=1e-7, max=1 - 1e-7)
    lpt = p_true.log().detach().requires_grad_(True)
    # negative literals get weight 1 (log 0): a model then weighs prod_v p_v(value_v),
    # the same WMC the tensor programs compute (see cnf.build_log_lit_probs)
    lpf = torch.zeros_like(lpt).detach()
    with torch.enable_grad():
        lw = module(lpt, lpf).sum(-1)
        (grad,) = torch.autograd.grad(lw.sum(), lpt)
    marg = []
    for k in range(2 * N):
        lo, hi = spec.var_slice(y_varname(k))
        g = grad[:, lo:hi].clamp(min=0)
        marg.append(g / g.sum(-1, keepdim=True).clamp(min=1e-12))
    # model count with every literal free (weight 1 -> log 0)
    z = torch.zeros(1, spec.nb_vars, device=device)
    log_mc = module(z, z).sum(-1).item()
    # WMC fidelity draws: positive literals of the weighted vars get log w,
    # negatives and latents stay at weight 1 (log 0)
    from experiments.utils.wmc_bench import sample_dirichlet_weights

    weights = sample_dirichlet_weights(wmc_weight_dims(N))
    K = next(iter(weights.values())).shape[0]
    lpt_w = torch.zeros(K, spec.nb_vars, device=device)
    for name, w in weights.items():
        lo, hi = spec.var_slice(name)
        lpt_w[:, lo:hi] = w.clamp(min=1e-300).log().to(device=device,
                                                       dtype=torch.float32)
    wmc_log = [round(float(v), 8)
               for v in module(lpt_w, torch.zeros_like(lpt_w)).sum(-1)]
    return torch.stack(marg, 1), {
        "wmc_log": wmc_log,
        "nb_vars": spec.nb_vars, "nb_clauses": len(spec.clauses),
        "n_factors": len(factors), "sdd_size": cinfo["sdd_size"],
        "strategy": cinfo["strategy"],
        "compile_time": compile_time, "log_mc": log_mc,
    }


RUNNERS = {"fuzzy": run_fuzzy, "apricot": run_apricot, "sdd": run_sdd}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--program", required=True)
    ap.add_argument("--method", required=True, choices=list(RUNNERS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reduce_to", type=int, default=2)
    ap.add_argument("--rmax", type=int, default=512)
    ap.add_argument("--rmax_init", type=int, default=512)
    ap.add_argument("--num_partitions", type=int, default=None)
    ap.add_argument("--eager", action="store_true",
                    help="eagerly eliminate latents occurring in exactly two factors")
    ap.add_argument("--elim_carries", action="store_true",
                    help="also eliminate the carries (implies the fixed chain var order)")
    ap.add_argument("--contraction", default="tree", choices=["tree", "ve", "ordered"],
                    help="ve = variable-elimination contraction (apricot/ve.py)")
    ap.add_argument("--fixed_order", action="store_true",
                    help="use the fixed chain var order without eliminating carries")
    ap.add_argument("--nsamples", type=int, default=64)
    ap.add_argument("--input_conf", type=float, default=1.0,
                    help="mass on the true input digit; the rest spread over the other 9. "
                         "1.0 = one-hot. Tests how the readout degrades with input entropy.")
    ap.add_argument("--sdd_strategy", default="sequential", choices=["sequential", "aco"])
    ap.add_argument("--sdd_budget_s", type=float, default=1800.0)
    a = ap.parse_args()

    from experiments.mnistmul.programs import reference_forward

    dev = torch.device(a.device)
    combos = sample_inputs(a.N, a.nsamples)
    d = torch.tensor(combos, device=dev)
    probs = torch.nn.functional.one_hot(d, 10).float()
    if a.input_conf < 1.0:
        probs = probs * a.input_conf + (1 - probs) * (1 - a.input_conf) / 9
    truth = torch.tensor([reference_forward(list(c[:a.N]), list(c[a.N:]))[0] for c in combos],
                         device=dev)

    out = {"N": a.N, "program": a.program, "method": a.method,
           "input_conf": a.input_conf}
    if a.method == "apricot":
        out.update({"reduce_to": a.reduce_to, "rmax": a.rmax, "rmax_init": a.rmax_init,
                    "num_partitions": a.num_partitions, "eager": a.eager,
                    "elim_carries": a.elim_carries, "fixed_order": a.fixed_order,
                    "contraction": a.contraction})
    if a.method == "sdd":
        out["reduce_to"] = 1
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    try:
        marg, info = RUNNERS[a.method](
            a.N, a.program, probs, dev,
            reduce_to=(1 if a.method == "sdd" else a.reduce_to),
            rmax=a.rmax, rmax_init=a.rmax_init, num_partitions=a.num_partitions,
            eager=a.eager, elim_carries=a.elim_carries, fixed_order=a.fixed_order,
            contraction=a.contraction,
            strategy=a.sdd_strategy, budget_s=a.sdd_budget_s)
        out.update(_metrics(marg, truth))
        out.update(info)
        if "log_mc" in info:
            out["logmc_exact"] = round(2 * a.N * math.log(10), 4)
            out["logmc_err"] = round(abs(info["log_mc"] - 2 * a.N * math.log(10)), 4)
        out["ok"] = True
    except Exception as e:  # noqa: BLE001
        out.update({"ok": False, "error": f"{type(e).__name__}: {str(e)[:120]}"})
    if dev.type == "cuda":
        out["peak_gib"] = round(torch.cuda.max_memory_allocated(dev) / 2**30, 2)
    print("MCRESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
