"""Compilation cost of each method on MNISTAdd, independent of any training.

For each ``N`` and method this reports what the compiled artefact *is* (how many factors,
how big, what rank) and what it cost to build — plus a correctness check, so a fast
compile that got the semantics wrong cannot hide in the table:

* ``apricot`` / ``apricot+elim`` — max marginal error against the dense reference
  (``programs.dense_joint_wmc``), for the ``N`` where the dense contraction is feasible.
* ``sdd`` — the log model count, which must be exactly ``2N log 10`` (every assignment of
  the ``2N`` input digits extends to exactly one model).

Usage::

    python -m experiments.mnistadd.bench_compile --N 1 2 4 15 100 [--device cpu]
"""

from __future__ import annotations

import argparse
import logging
import math
import time

import torch
from symtt.inner_products import prebroadcast_for_inner, weighted_inner, weighted_inner_loss

from apricot import ProductPipeline
from apricot.configs import (
    HTTRoundConfig,
    PartitioningConfig,
    ProductAPRICOTConfig,
    TreeMultiplierConfig,
)
from experiments.mnistadd.cnf import build_cnf, literal_order
from experiments.mnistadd.programs import (
    a_varname,
    b_varname,
    carry_varnames,
    dense_factor_wmc,
    dense_joint_wmc,
    fixed_var_order,
    get_factors,
    latent_domains,
    y_varname,
)
from experiments.utils.wmc_bench import sample_dirichlet_weights, summarize_vs_ref

DENSE_CHECK_MAX_N = 4  # above this the dense reference cannot be contracted


# ---------------------------------------------------------------------------
# WMC fidelity: per-draw log-WMCs under the shared Dirichlet protocol
# (weights on inputs a_i/b_i and outputs y_k; carries marginalized).
# ---------------------------------------------------------------------------
def wmc_weight_dims(N: int) -> list[tuple[str, int]]:
    """Canonical (name, dim) order of the weighted variables — inputs then outputs."""
    dims = [(a_varname(i), 10) for i in range(N)]
    dims += [(b_varname(i), 10) for i in range(N)]
    dims += [(y_varname(k), 10) for k in range(N + 1)]
    return dims


def wmc_apricot(mod, weights: dict[str, torch.Tensor], device: torch.device) -> list[float]:
    prepared, order = prebroadcast_for_inner(mod.tt_factors, mod.var_order)
    dims: dict[str, int] = {}
    for f in mod.tt_factors:
        for name, dim in zip(f.names, f.tt.dims):
            dims[name] = dim
    K = next(iter(weights.values())).shape[0]
    named = {n: torch.ones(K, d, device=device) for n, d in dims.items()}
    for n, w in weights.items():
        if n in named:
            named[n] = w.to(device=device, dtype=torch.float32)
    m, s = weighted_inner_loss(prepared, named, order, skip_broadcast=True)
    return (m.clamp(min=1e-300).log() + s).tolist()


def wmc_sdd(spec, node, weights: dict[str, torch.Tensor]) -> list[float]:
    """Per-draw log-WMC via pysdd. Negative literals get weight 1 (log 0) — the
    convention under which a model weighs ``prod_v w_v(value_v)`` (see cnf.py)."""
    K = next(iter(weights.values())).shape[0]
    out = []
    wmc = node.wmc(log_mode=True)
    for lit in range(1, spec.nb_vars + 1):
        wmc.set_literal_weight(lit, 0.0)   # latents keep weight 1 unless overwritten
        wmc.set_literal_weight(-lit, 0.0)
    for j in range(K):
        for name, w in weights.items():
            lo, hi = spec.var_slice(name)
            lw = w[j].clamp(min=1e-300).log()
            for t in range(hi - lo):
                wmc.set_literal_weight(lo + t + 1, float(lw[t]))
        out.append(wmc.propagate())
    return out


def wmc_fuzzy(N: int, weights: dict[str, torch.Tensor]) -> list[float]:
    """Product of per-clause WMCs under the sampled weights (what fuzzy computes)."""
    factors = get_factors(N)
    K = next(iter(weights.values())).shape[0]
    named = {}
    for f in factors:
        for name, dim in zip(f.names, f.tensor.shape):
            named.setdefault(name, torch.ones(K, dim))
    for n, w in weights.items():
        named[n] = w.float()
    total = torch.zeros(K, dtype=torch.float64)
    for f in factors:
        total += dense_factor_wmc(f, named).double().clamp(min=1e-300).log()
    return total.tolist()


def compile_apricot(N: int, device: torch.device, eliminate: bool, rmax: int = 500,
                 reduce_to: int = 2):
    factors = get_factors(N)
    t0 = time.time()
    res = ProductPipeline(
        TreeMultiplierConfig(record_fuzzy=False, record_global_metrics=False),
        ProductAPRICOTConfig(reduce_to=reduce_to, rmax=rmax, rmax_init=rmax, eps=1e-8),
        PartitioningConfig(max_size=-1, num_partitions=None),
        HTTRoundConfig(),
    ).compile(
        factors=factors,
        device=device,
        seed=0,
        record_multiplication_details=False,
        var_order=fixed_var_order(N),
        eliminate_names=carry_varnames(N) if eliminate else None,
    )
    elapsed = time.time() - t0
    mod = res.apricot_module
    return factors, mod, elapsed


def apricot_marginal_error(N: int, factors, mod, device: torch.device) -> float:
    """Max abs deviation of the per-digit marginals from the dense reference."""
    prepared, order = prebroadcast_for_inner(mod.tt_factors, mod.var_order)
    torch.manual_seed(0)
    B = 8
    probs = torch.rand(B, 2 * N, 10)
    probs = probs / probs.sum(-1, keepdim=True)
    named = {}
    for i in range(N):
        named[a_varname(i)] = probs[:, i, :].to(device)
        named[b_varname(i)] = probs[:, N + i, :].to(device)
    for name, dim in latent_domains(N).items():
        named[name] = torch.ones(B, dim, device=device)
    cpu_named = {n: v.cpu() for n, v in named.items()}
    err = 0.0
    for k in range(N + 1):
        m, s = weighted_inner(
            prepared, named, order, keep_names=[y_varname(k)], skip_broadcast=True
        )
        got = (m * s.exp()).cpu()
        ref = dense_joint_wmc(factors, cpu_named, keep_name=y_varname(k))
        err = max(err, (got - ref).abs().max().item())
    return err


def tt_params(mod) -> int:
    """Number of stored TT parameters: sum over cores of ``r_k * n_k * r_{k+1}``."""
    total = 0
    for f in mod.tt_factors:
        ranks, dims = f.tt.ranks, f.tt.dims
        total += sum(ranks[k] * dims[k] * ranks[k + 1] for k in range(len(dims)))
    return total


def fuzzy_params(N: int) -> int:
    """Entries in the raw clause tables the fuzzy baseline keeps (no compilation)."""
    return sum(int(f.tensor.numel()) for f in get_factors(N))


# ---------------------------------------------------------------------------
# Compilation tags, in the style of experiments/visudo/plot_pareto_9.py
#
#   APRICOT : K0 --TT-SVD (r_init)--> --n x (r)--> K     (teal / orange / magenta)
#   SDD  : K0 --KC--> K                               (amber / magenta)
#   fuzzy: K0                                          (nothing is compiled)
#
# `K0` is the number of program clauses (N+1), `K` the compiled factor count.
# ---------------------------------------------------------------------------
def initial_tt_ranks(N: int, eps: float = 1e-8, rmax: int = 500) -> list[int]:
    """Max TT rank each clause ACTUALLY gets from TT-SVD (not the ``rmax_init`` cap).

    Set by the clause structure, not by the cap: the cut after ``(c_in, a, b)`` only has
    to carry the column sum ``c_in + a + b in 0..19``, so a middle clause is rank 20;
    clause 0 has no incoming carry (``a+b in 0..18``) so it is 19; the top clause carries
    one carry bit, so it is 2. None of these ever approach ``rmax_init``.
    """
    order = fixed_var_order(N)
    return [
        max(f.permute_names(order, ignore_missing=True)
             .tt_svd(eps=eps, rmax=rmax, verbose=False).tt.ranks)
        for f in get_factors(N)
    ]


def apricot_tag(k0: int, k: int, n_mults: int, rmax_init: int, rmax: int) -> tuple[str, str]:
    txt = f"{k0} -[TT-SVD ({rmax_init})]-> "
    if n_mults:
        txt += f"-[{n_mults}x ({rmax})]-> "
    txt += str(k)
    parts = [str(k0),
             r"\textcolor{teal}{\underset{\text{ (" + str(rmax_init)
             + r")}}{\overset{\TTSVD}{\to}}}"]
    if n_mults:
        parts.append(r"\textcolor{orange}{\underset{\text{ (" + str(rmax)
                     + r")}}{\overset{\text{" + f"{n_mults}x" + r"}}{\to}}}")
    parts.append(r"\textcolor{magenta}{" + str(k) + r"}")
    return txt, "$" + r"\,".join(parts) + "$"


def sdd_tag(k0: int, k: int = 1) -> tuple[str, str]:
    """``k0`` is the number of GROUNDED CNF clauses, which is what ``compile_sequential``
    folds one at a time -- not the ``N+1`` program clauses. SDD needs a Boolean encoding
    first (indicator literals + exactly-one), so its starting point is two orders of
    magnitude larger than APRICOT's and fuzzy's, which consume the categorical factors
    directly.
    """
    txt = f"{k0} -[KC]-> {k}"
    latex = ("$" + r"\,".join([
        str(k0),
        r"\textcolor[HTML]{FFBE2A}{\overset{\KC}{\to}}",
        r"\textcolor{magenta}{" + str(k) + r"}",
    ]) + "$")
    return txt, latex


def fuzzy_tag(k0: int) -> tuple[str, str]:
    return str(k0), "$" + r"\textcolor{magenta}{" + str(k0) + r"}$"


def fmt_mc(log_mc: float) -> str:
    """`log MC` -> decimal mantissa/exponent, so 10**200 does not overflow a float."""
    log10 = log_mc / math.log(10)
    e = math.floor(log10)
    mant = 10 ** (log10 - e)
    if round(mant, 4) >= 10.0:  # rounding pushed it over: carry into the exponent
        mant, e = mant / 10, e + 1
    return f"{mant:.4f}e{e:+d}"


def log_mc_apricot(mod, device: torch.device) -> float:
    """Log model count of the compiled TT: the WMC with every variable weighted 1.

    Read out in (mantissa, log-scale) form — at ``N=100`` the count is ``10**200``, which
    no float32 can hold.
    """
    prepared, order = prebroadcast_for_inner(mod.tt_factors, mod.var_order)
    dims: dict[str, int] = {}
    for f in mod.tt_factors:
        for name, dim in zip(f.names, f.tt.dims):
            dims[name] = dim
    ones = {n: torch.ones(1, d, device=device) for n, d in dims.items()}
    m, s = weighted_inner_loss(prepared, ones, order, skip_broadcast=True)
    return float(m.clamp(min=1e-300).log() + s)


def log_mc_fuzzy(N: int) -> float:
    """Fuzzy model count, per ``apricot.fuzzy.xfuzzy_mc``: the probability that a uniformly
    random assignment satisfies each clause (``marg(f) / f.numel()``), multiplied over
    the clauses, times the total number of assignments — each variable's domain counted
    **once**. Exact when the factors share no variables; here they share the carries, so
    it is the independence approximation the fuzzy baseline makes.

    On this program it happens to be exact at every ``N`` (measured to 4e-15): the
    per-clause satisfying fractions telescope against the world count. That exactness is
    what the *weighted* column exposes as an artifact of uniform weights — fuzzy's WMC
    is off by ~``2**N`` under random Dirichlet weights (see ``wmc_fuzzy``).
    """
    factors = get_factors(N)
    dims: dict[str, int] = {}
    for f in factors:
        for name, dim in zip(f.names, f.tensor.shape):
            dims[name] = dim
    log_mc = sum(math.log(d) for d in dims.values())
    for f in factors:
        frac = float(f.tensor.double().mean())
        log_mc += math.log(max(frac, 1e-300))
    return log_mc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="+", default=[1, 2, 4, 15, 100])
    ap.add_argument("--device", nargs="+", default=["cpu"],
                    help="device(s) to compile APRICOT on; one compile-time column each. "
                         "SDD is pysdd/CPU-only regardless.")
    args = ap.parse_args()
    logging.disable(logging.INFO)
    devices = [torch.device(d) for d in args.device]

    # Warm pysdd: the first SddManager in a process costs ~2-7s of init regardless
    # of formula size, which would otherwise be charged to whichever N runs first.
    from experiments.mnistadd.main_sddaco import compile_sequential

    _warm = build_cnf(1)
    compile_sequential(_warm, literal_order(_warm))

    rows = []
    for N in args.N:
        exact = 2 * N * math.log(10)  # every input assignment extends to exactly 1 model
        weights = sample_dirichlet_weights(wmc_weight_dims(N))
        wmc_lists: dict[str, list[float]] = {}

        # `apricot+elim` stops eliminating once `reduce_to` factors remain (apricot/mult.py),
        # so with reduce_to=2 the LAST carry survives as a TT mode. reduce_to=1 collapses
        # every carry into a single factor -- that is the artefact the training runs used.
        for label, eliminate, rt in (("apricot", True, 1),):
            times, mod, device = {}, None, None
            for dev in devices:
                # warm the device once so its init cost is not charged to the compile
                compile_apricot(1, dev, False, reduce_to=2)
                factors, mod, secs = compile_apricot(N, dev, eliminate, reduce_to=rt)
                times[str(dev)] = secs
                device = dev
            lmc = log_mc_apricot(mod, device)
            wmc_lists[label] = wmc_apricot(mod, weights, device)
            rows.append({
                "N": N, "method": label,
                "size": f"{len(mod.tt_factors)} TT, rank {max(max(f.tt.ranks) for f in mod.tt_factors)}",
                "params": f"{tt_params(mod):,}",
                # actual ranks, not the caps: rmax_init/rmax=500 are never binding here
                "tag": apricot_tag(N + 1, len(mod.tt_factors), N + 1 - len(mod.tt_factors),
                                max(initial_tt_ranks(N)),
                                max(max(f.tt.ranks) for f in mod.tt_factors)),
                "log_mc": lmc, "err": abs(lmc - exact),
                "ratio": math.exp(lmc - exact), "times": times,
            })

        spec = build_cnf(N)
        t0 = time.time()
        sdd_factors, info = compile_sequential(spec, literal_order(spec))
        secs = time.time() - t0
        wmc = sdd_factors[0].sdd.wmc(log_mode=True)
        for lit in range(1, spec.nb_vars + 1):
            wmc.set_literal_weight(lit, 0.0)
            wmc.set_literal_weight(-lit, 0.0)
        lmc = wmc.propagate()
        wmc_lists["sdd"] = wmc_sdd(spec, sdd_factors[0].sdd, weights)
        rows.append({
            "N": N, "method": "sdd",
            "size": f"1 circuit ({spec.nb_vars} lits)",
            "params": f"{info['sdd_size']:,} nodes", "tag": sdd_tag(len(spec.clauses)),
            "log_mc": lmc, "err": abs(lmc - exact),
            "ratio": math.exp(lmc - exact), "times": {"cpu": secs},
        })

        lmc = log_mc_fuzzy(N)
        wmc_lists["fuzzy"] = wmc_fuzzy(N, weights)
        rows.append({
            "N": N, "method": "fuzzy", "size": f"{N + 1} raw clauses",
            "params": f"{fuzzy_params(N):,}", "tag": fuzzy_tag(N + 1),
            "log_mc": lmc, "err": abs(lmc - exact),
            "ratio": math.exp(lmc - exact), "times": {},
        })
        # WMC fidelity vs the SDD reference (same draws for every method)
        for r in rows:
            if r["N"] == N and r["method"] in wmc_lists:
                r.update(summarize_vs_ref(wmc_lists[r["method"]], wmc_lists["sdd"]))
        print(f"...N={N} done", flush=True)

    print()
    devnames = [str(d) for d in devices]
    for r in rows:
        print(f"% LaTeX tag  N={r['N']:<4d} {r['method']:<6s}  {r['tag'][1]}")
    print()
    print("exact log MC = 2N log 10 ; device columns are APRICOT compile time "
          "(SDD is pysdd/CPU-only)")
    cols = " | ".join(f"compile {d}" for d in devnames)
    print(f"| N | method | tag | artifact | params | MC estimate | exact MC | log MC | "
          f"log MC error | MC ratio | WMC ratio (med) | WMC log err (med) | {cols} |")
    print("|" + "---|" * (12 + len(devnames)))
    for r in rows:
        ratio = f"{r['ratio']:.6g}" if r["ratio"] < 1e6 else f"{r['ratio']:.3e}"
        t = " | ".join(f"{r['times'][d]:.2f}s" if d in r["times"] else "-"
                       for d in devnames)
        if "wmc_ratio_median" in r:
            wr = r["wmc_ratio_median"]
            wmc_cols = (f"{wr:.6g}" if wr < 1e6 else f"{wr:.3e}") + \
                       f" | {r['wmc_logerr_median']:.2e}"
        else:
            wmc_cols = "- | -"
        print(f"| {r['N']} | {r['method']} | `{r['tag'][0]}` | {r['size']} | {r['params']} | "
              f"{fmt_mc(r['log_mc'])} | 1.0000e+{2 * r['N']} | {r['log_mc']:.4f} | "
              f"{r['err']:.2e} | {ratio} | {wmc_cols} | {t} |")


if __name__ == "__main__":
    main()
