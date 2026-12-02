"""Compilation cost and fidelity of each method on the CLEVR programs, without training.

The comparison is a 2x2 of **compiler** x **grounding**:

===================  ===========================  ==================================
                     joint key ``--attrs 96``     per-attribute ``--attrs 3,8,2,2``
===================  ===========================  ==================================
APRICOT                 1 mode of size 96/object     4 modes (3,8,2,2)/object
SDD                  96 literals + C(96,2) EO     15 literals + 33 EO clauses
===================  ===========================  ==================================

APRICOT pays nothing to keep a categorical variable categorical; SDD must ground it into
indicator literals plus exactly-one (EO) constraints, which at ``D=96`` is 96% of the CNF.
Splitting into attributes shrinks that grounding 123x for SDD, at the cost of wider
relation clauses. For APRICOT the split alone changes nothing — only the *layout* does, and
``--layout attribute_major`` helps a single pair but loses on the conjunction from ``m~4``
(see ``README.md``).

Model counts are always checked against the exact reference (``programs.log_mc_exact``),
so a fast compile that got the semantics wrong cannot hide in the table.

Usage::

    python -m experiments.clevr.bench_compile --program diff --m 3 4 5 \\
        --attrs 96 3,8,2,2 --rmax 32 128 512
    python -m experiments.clevr.bench_compile --program diff --m 3 4 5 \\
        --attrs 12 3,4 2,6 2,2,3 --rmax 128        # same D, four factorizations
"""

from __future__ import annotations

import argparse
import logging
import math
import multiprocessing as mp
import time

import torch
from symtt.inner_products import prebroadcast_for_inner, weighted_inner_loss

from apricot import ProductPipeline
from apricot.configs import (
    HTTRoundConfig,
    PartitioningConfig,
    ProductAPRICOTConfig,
    TreeMultiplierConfig,
)
from experiments.clevr.cnf import build_cnf, exactly_one_share, literal_order
from experiments.clevr.programs import (
    as_attrs,
    eliminable_names,
    fuzzy_log_wmc,
    get_factors,
    key_domain,
    latent_domains,
    log_mc_exact,
    var_order,
    x_varname,
    y_varname,
)
from experiments.utils.wmc_bench import sample_dirichlet_weights, summarize_vs_ref


# ---------------------------------------------------------------------------
# APRICOT
# ---------------------------------------------------------------------------
def compile_apricot(m, attrs, program, device, rmax, layout="object_major",
                 reduce_to=2, ntries=3, contraction="ve", eliminate=True, seed=0,
                 max_elim_gib=12.0):
    """Compile the program into ``reduce_to`` rounded TT factors.

    ``reduce_to=2`` matches ``apricot/ve.py``'s default and what MNISTAdd/MNISTMul do, and it
    is not a detail: the final merge is the most expensive and most heavily truncated one,
    and it is **unnecessary**. ``weighted_inner`` contracts a *list* of factors jointly
    against the weights -- one rank index per factor, each variable summed once -- so the
    last product is formed exactly inside the inner product, at no rank cost. Forcing
    ``reduce_to=1`` (as an earlier version of this file did) pays a rounded product to reach
    a single factor and buys nothing. Measured on `diff` $D{=}24$, $r{=}256$: the MC
    ratio improves 1.1123 -> 1.0769 at m=10, 1.0348 -> 1.0247 at m=8, and compilation is
    also faster.

    ``eliminate``/``contraction`` are what keep the ``countdiff`` program tractable: its
    ``D*m + D`` running latents are each closed by two adjacent clauses, so summing them
    out as soon as they close stops them riding along as TT modes (``apricot/ve.py``). This
    mirrors MNISTAdd's ``eliminate_carries`` and MNISTMul's ``contraction=ve``. For
    ``diff`` there are no latents and both flags are inert.
    """
    factors = get_factors(m, attrs, program)
    elim = eliminable_names(m, attrs, program) if eliminate else None
    t0 = time.time()
    res = ProductPipeline(
        TreeMultiplierConfig(record_fuzzy=False, record_global_metrics=False,
                             ntries=ntries),
        ProductAPRICOTConfig(reduce_to=reduce_to, rmax=rmax, rmax_init=rmax, eps=1e-10),
        PartitioningConfig(max_size=-1, num_partitions=None),
        HTTRoundConfig(),
    ).compile(
        factors=factors,
        device=device,
        seed=seed,
        record_multiplication_details=False,
        var_order=var_order(m, attrs, program, layout),
        eliminate_names=elim or None,
        contraction=contraction,
        max_elim_gib=max_elim_gib,
    )
    return factors, res.apricot_module, time.time() - t0


def tt_params(mod) -> int:
    """Stored TT parameters: ``sum_k r_k n_k r_{k+1}`` over every core."""
    return sum(
        sum(f.tt.ranks[k] * f.tt.dims[k] * f.tt.ranks[k + 1] for k in range(len(f.tt.dims)))
        for f in mod.tt_factors
    )


def log_mc_apricot(mod, device: torch.device) -> float:
    """Log model count of the compiled TT: the WMC with every variable weighted 1."""
    prepared, order = prebroadcast_for_inner(mod.tt_factors, mod.var_order)
    dims: dict[str, int] = {}
    for f in mod.tt_factors:
        for name, dim in zip(f.names, f.tt.dims):
            dims[name] = dim
    ones = {n: torch.ones(1, d, device=device) for n, d in dims.items()}
    val, scale = weighted_inner_loss(prepared, ones, order, skip_broadcast=True)
    return float(val.clamp(min=1e-300).log() + scale)


# ---------------------------------------------------------------------------
# SDD — same strategy as experiments/mnistadd/main_sddaco.compile_sequential
# ---------------------------------------------------------------------------
def compile_sdd_guarded(m, attrs, program, layout, budget_s, mem_gib):
    """Compile the CNF in a **child process** capped in both time and memory.

    pysdd is a C extension: when it runs out of memory it does not raise, it takes the
    whole process down (and on a shared box, a big enough SDD will take the machine with
    it). APRICOT by contrast raises ``OutOfMemoryError`` and can be caught in-process. So the
    SDD compile is isolated: the child sets ``RLIMIT_AS`` and the parent joins with a
    deadline, reporting a normal "did not finish" row for a timeout, an OOM kill, or a
    segfault alike. ``budget_s`` still applies inside the child between clauses, which
    catches the slow-but-not-fatal case earlier.

    The context **must** be ``spawn``, not ``fork``. ``RLIMIT_AS`` caps *virtual* address
    space, and a forked child inherits the parent's mappings -- including the tens of GiB
    of virtual memory an active CUDA context reserves. Under ``fork`` the child therefore
    starts already deep into its budget and reports a spurious OOM, the more so the larger
    the preceding APRICOT run: measured, ``countdiff`` D=12 m=7 "OOM"d after a ``rmax=2048`` APRICOT
    cell but compiles in 655s (22.4M nodes) from a clean process. ``spawn`` starts a fresh
    interpreter that never touches a GPU, so the cap measures pysdd alone.

    Returns ``(size, secs, log_mc)`` or ``(None, None, reason)``.
    """
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_sdd_worker,
                       args=(m, attrs, program, layout, budget_s, mem_gib, q))
    proc.start()
    proc.join(timeout=budget_s + 60.0)
    if proc.is_alive():
        proc.terminate()
        proc.join(10.0)
        if proc.is_alive():
            proc.kill()
        return None, None, f"killed after {budget_s + 60.0:.0f}s wall clock", None
    try:
        status, *payload = q.get_nowait()
    except Exception:  # noqa: BLE001 — child died without putting anything
        return None, None, (f"child died (exit {proc.exitcode}) — "
                            f"out of memory at the {mem_gib} GiB cap, or segfault"), None
    if status == "ok":
        size, secs, lmc, wmc_list = payload
        return size, secs, lmc, wmc_list
    return None, None, f"{payload[0]}: {payload[1]}", None


def _sdd_worker(m, attrs, program, layout, budget_s, mem_gib, q):
    """Child entry point: cap memory, compile, hand back scalars (SDDs do not pickle)."""
    import resource

    cap = int(mem_gib * (1 << 30))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    except (ValueError, OSError):  # e.g. macOS: RLIMIT_AS cannot be lowered; run uncapped
        pass
    try:
        spec = build_cnf(m, attrs, program, layout)
        mgr, node, secs = compile_sdd(spec, budget_s=budget_s)
        weights = sample_dirichlet_weights(wmc_weight_dims(m, attrs, program))
        q.put(("ok", node.size(), secs, log_mc_sdd(mgr, node),
               wmc_sdd_node(spec, node, weights)))
    except MemoryError:
        q.put(("err", "MemoryError", f"exceeded the {mem_gib} GiB cap"))
    except Exception as e:  # noqa: BLE001
        q.put(("err", type(e).__name__, str(e)[:200]))


def compile_sdd(spec, budget_s: float | None = None):
    from pysdd.sdd import SddManager, Vtree

    t0 = time.time()
    vtree = Vtree(var_count=spec.nb_vars, var_order=literal_order(spec),
                  vtree_type="balanced")
    mgr = SddManager.from_vtree(vtree)
    mgr.auto_gc_and_minimize_off()
    node = mgr.true()
    for i, clause in enumerate(spec.clauses):
        disj = mgr.false()
        for x in clause:
            disj = disj | mgr.literal(x)
        node = node & disj
        if budget_s is not None and time.time() - t0 > budget_s:
            raise TimeoutError(
                f"exceeded {budget_s}s at clause {i + 1}/{len(spec.clauses)} "
                f"(size={node.size()})"
            )
    return mgr, node, time.time() - t0


# ---------------------------------------------------------------------------
# WMC fidelity (see experiments/utils/wmc_bench.py for the shared protocol):
# Dirichlet weights on the attribute variables (and Y for `countdiff`); the S/T
# chains stay marginalized. Same seed in parent and SDD worker => same draws.
# ---------------------------------------------------------------------------
def wmc_weight_dims(m: int, attrs, program: str) -> list[tuple[str, int]]:
    al = as_attrs(attrs)
    dims = [(x_varname(a, i), al[a]) for i in range(m) for a in range(len(al))]
    if program == "countdiff":
        dims.append((y_varname(), m + 1))
    return dims


def wmc_apricot(mod, weights, device) -> list[float]:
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
    val, scale = weighted_inner_loss(prepared, named, order, skip_broadcast=True)
    return (val.clamp(min=1e-300).log() + scale).tolist()


def wmc_fuzzy(m, attrs, program, weights) -> list[float]:
    factors = get_factors(m, attrs, program)
    K = next(iter(weights.values())).shape[0]
    named = {n: w.float() for n, w in weights.items()}
    for name, dim in latent_domains(m, attrs, program).items():
        if name not in named:
            named[name] = torch.ones(K, dim)
    return fuzzy_log_wmc(factors, named).double().tolist()


def wmc_sdd_node(spec, node, weights) -> list[float]:
    """Per-draw log-WMC via pysdd. Multi-valued variables weight their positive
    indicator literals (negatives stay 1); a binary variable is ground to a single
    signed literal, so it weights both polarities."""
    K = next(iter(weights.values())).shape[0]
    wmc = node.wmc(log_mode=True)
    for lit in range(1, spec.nb_vars + 1):
        wmc.set_literal_weight(lit, 0.0)
        wmc.set_literal_weight(-lit, 0.0)
    out = []
    for j in range(K):
        for name, w in weights.items():
            lo, hi = spec.var_slice(name)
            lw = w[j].clamp(min=1e-300).log()
            if hi - lo == 1 and w.shape[1] == 2:  # binary: one signed literal
                wmc.set_literal_weight(lo + 1, float(lw[1]))
                wmc.set_literal_weight(-(lo + 1), float(lw[0]))
            else:
                for t in range(hi - lo):
                    wmc.set_literal_weight(lo + t + 1, float(lw[t]))
        out.append(wmc.propagate())
    return out


def log_mc_sdd(mgr, node) -> float:
    wmc = node.wmc(log_mode=True)
    for lit in range(1, mgr.var_count() + 1):
        wmc.set_literal_weight(lit, 0.0)
        wmc.set_literal_weight(-lit, 0.0)
    return wmc.propagate()


def log_mc_fuzzy(m, attrs, program) -> tuple[float, int]:
    """Fuzzy model count, per ``apricot.fuzzy.xfuzzy_mc``: the probability that a uniformly
    random assignment satisfies each clause (``marg(f) / f.numel()``), multiplied over
    the clauses, times the total number of assignments — each variable's domain counted
    **once**. Exact when clauses share no variables; the deviation measures the
    independence approximation, not double-counted world volume.

    (The *weighted* fuzzy quantity in ``wmc_fuzzy`` stays the raw product of per-clause
    WMCs, because that is literally the objective the fuzzy baseline trains on.)
    """
    factors = get_factors(m, attrs, program)
    dims: dict[str, int] = {}
    for f in factors:
        for name, dim in zip(f.names, f.tensor.shape):
            dims[name] = dim
    log_mc = sum(math.log(d) for d in dims.values())
    for f in factors:
        frac = float(f.tensor.double().mean())
        log_mc += math.log(max(frac, 1e-300))
    return log_mc, sum(int(f.tensor.numel()) for f in factors)


def fmt_mc(log_mc: float) -> str:
    if not math.isfinite(log_mc):
        return "-inf"
    log10 = log_mc / math.log(10)
    e = math.floor(log10)
    mant = 10 ** (log10 - e)
    if round(mant, 4) >= 10.0:
        mant, e = mant / 10, e + 1
    return f"{mant:.4f}e{e:+d}"


def parse_attrs(spec: str) -> list[int]:
    """``"96"`` -> ``[96]`` (joint key); ``"3,8,2,2"`` -> ``[3, 8, 2, 2]``."""
    return [int(x) for x in spec.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", default="diff", choices=["diff", "countdiff"])
    ap.add_argument("--m", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--attrs", nargs="+", default=["96", "3,8,2,2"],
                    help="one grounding per entry; comma-separated attribute domains")
    ap.add_argument("--layout", nargs="+", default=["object_major"],
                    choices=["object_major", "attribute_major"])
    ap.add_argument("--rmax", type=int, nargs="+", default=[128])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sdd-budget", type=float, default=300.0,
                    help="seconds before the SDD compile is abandoned")
    ap.add_argument("--sdd-mem-gib", type=float, default=32.0,
                    help="hard RLIMIT_AS for the isolated SDD child process")
    ap.add_argument("--skip-sdd", action="store_true")
    ap.add_argument("--skip-apricot", action="store_true")
    ap.add_argument("--ntries", type=int, default=3,
                    help="random pairings the tree multiplier tries per merge round")
    ap.add_argument("--contraction", default="ve", choices=["tree", "ve", "ordered"],
                    help="'ve' marginalizes each latent as soon as it is closed; "
                         "'ordered' adds factors in variable order, grouped by last variable")
    ap.add_argument("--max-elim-gib", type=float, default=12.0,
                    help="largest exact product (GiB) formed before rounding; bigger "
                         "merges use the rounded product directly")
    ap.add_argument("--no-eliminate", action="store_true",
                    help="keep the running latents as TT modes (ablation)")
    args = ap.parse_args()
    logging.disable(logging.INFO)
    device = torch.device(args.device)

    # Warm both compilers: the first SddManager and the first CUDA context each cost
    # seconds regardless of problem size, which would otherwise be charged to whichever
    # cell happens to run first.
    if not args.skip_apricot:
        compile_apricot(3, [4], args.program, device, rmax=16, ntries=args.ntries,
                     contraction=args.contraction,
                     eliminate=not args.no_eliminate)
    if not args.skip_sdd:
        compile_sdd(build_cnf(3, [4], args.program))

    rows = []

    def emit(**row) -> None:
        """Append and print immediately — a grid can take hours, so stream the rows.

        Reports the model count itself and the ``estimate / exact`` ratio, which say what
        the compiled artefact actually computes; the log error alone hides whether a
        method is out by a factor of 2 or of 10^30 (see MNISTAdd's fuzzy column).
        """
        rows.append(row)
        exact = log_mc_exact(row["m"], row["attrs"], args.program)
        secs = "-" if math.isnan(row["secs"]) else f"{row['secs']:.2f}s"
        if math.isnan(row["log_mc"]):
            got, ratio = "-", "-"
        else:
            got = fmt_mc(row["log_mc"])
            r = math.exp(row["log_mc"] - exact) if math.isfinite(exact) else math.nan
            ratio = f"{r:.6g}" if r < 1e6 else f"{r:.3e}"
        print(f"  m={row['m']:<2} D={row['D']:<4} {row['grounding']:<12} "
              f"{row['method']:<18} {row['artifact']:<40} {row['params']:>14} "
              f"MC {got:>12} vs {fmt_mc(exact):>12}  ratio {ratio:>10}  in {secs}",
              flush=True)

    for spec_str in args.attrs:
        attrs = parse_attrs(spec_str)
        D = key_domain(attrs)
        gname = "joint" if len(attrs) == 1 else f"attr[{spec_str}]"
        for m in args.m:
            if args.program == "diff" and m > D:
                # more objects than keys: all-different is unsatisfiable by pigeonhole,
                # so every method trivially agrees on a count of 0 and the cell is empty.
                print(f"  m={m} D={D} skipped (m > D: unsatisfiable by pigeonhole)",
                      flush=True)
                continue
            exact = log_mc_exact(m, attrs, args.program)
            tag = "" if not args.no_eliminate else "(keep)"
            weights = sample_dirichlet_weights(wmc_weight_dims(m, attrs, args.program))
            cell_wmc: dict[int, list[float]] = {}  # row index -> per-draw log-WMCs
            sdd_wmc: list[float] | None = None

            if not args.skip_apricot:
                for layout in args.layout:
                    for rmax in args.rmax:
                        try:
                            _, mod, secs = compile_apricot(
                                m, attrs, args.program, device, rmax, layout,
                                ntries=args.ntries, contraction=args.contraction,
                                eliminate=not args.no_eliminate,
                                max_elim_gib=args.max_elim_gib)
                        except (RuntimeError, MemoryError) as e:
                            emit(m=m, D=D, attrs=attrs, grounding=gname,
                                 method=f"apricot{tag} {layout[:4]} r={rmax}",
                                 artifact=f"FAILED ({type(e).__name__})", params="-",
                                 log_mc=math.nan, err=math.nan, secs=math.nan)
                            continue
                        lmc = log_mc_apricot(mod, device)
                        rank = max(max(f.tt.ranks) for f in mod.tt_factors)
                        cell_wmc[len(rows)] = wmc_apricot(mod, weights, device)
                        emit(m=m, D=D, attrs=attrs, grounding=gname,
                             method=f"apricot{tag} {layout[:4]} r={rmax}",
                             artifact=f"{len(mod.tt_factors)} TT, rank reached {rank}",
                             params=f"{tt_params(mod):,}", log_mc=lmc,
                             err=abs(lmc - exact), secs=secs)

            if not args.skip_sdd:
                for layout in args.layout:
                    spec = build_cnf(m, attrs, args.program, layout)
                    eo = exactly_one_share(spec)
                    desc = (f"{spec.nb_vars} lits, {len(spec.clauses):,} cl "
                            f"({100 * eo // max(len(spec.clauses), 1)}% EO)")
                    del spec
                    size, secs, lmc, wmc_list = compile_sdd_guarded(
                        m, attrs, args.program, layout, args.sdd_budget, args.sdd_mem_gib)
                    if size is None:
                        emit(m=m, D=D, attrs=attrs, grounding=gname,
                             method=f"sdd {layout[:4]}",
                             artifact=f"DID NOT FINISH ({lmc})", params="-",
                             log_mc=math.nan, err=math.nan, secs=math.nan)
                    else:
                        if sdd_wmc is None:
                            sdd_wmc = wmc_list  # reference: first finishing layout
                        cell_wmc[len(rows)] = wmc_list
                        emit(m=m, D=D, attrs=attrs, grounding=gname,
                             method=f"sdd {layout[:4]}", artifact=desc,
                             params=f"{size:,} nodes", log_mc=lmc,
                             err=abs(lmc - exact), secs=secs)

            lmc, params = log_mc_fuzzy(m, attrs, args.program)
            cell_wmc[len(rows)] = wmc_fuzzy(m, attrs, args.program, weights)
            emit(m=m, D=D, attrs=attrs, grounding=gname, method="fuzzy",
                 artifact=f"{len(get_factors(m, attrs, args.program))} raw clauses",
                 params=f"{params:,}", log_mc=lmc, err=abs(lmc - exact), secs=0.0)

            # WMC fidelity vs the SDD reference (same draws for every method).
            # Where the SDD did not compile the cells stay empty — by design.
            if sdd_wmc is not None:
                for idx, lw in cell_wmc.items():
                    rows[idx].update(summarize_vs_ref(lw, sdd_wmc))
                    r = rows[idx]
                    wr = r["wmc_ratio_median"]
                    print(f"    wmc[{r['method']:<18}] ratio(med) "
                          f"{wr:.6g}  |logerr|(med) {r['wmc_logerr_median']:.2e}"
                          f"  max {r['wmc_logerr_max']:.2e}", flush=True)

    print(f"\nprogram={args.program}  device={args.device}")
    print("| m | D | grounding | method | artifact | params | MC estimate | exact MC "
          "| MC ratio | log MC err | WMC ratio (med) | WMC log err (med) | compile |")
    print("|" + "---|" * 13)
    for r in rows:
        exact = log_mc_exact(r["m"], r["attrs"], args.program)
        err = "-" if math.isnan(r["err"]) else f"{r['err']:.2e}"
        secs = "-" if math.isnan(r["secs"]) else f"{r['secs']:.2f}s"
        if math.isnan(r["log_mc"]):
            ratio = "-"
        else:
            v = math.exp(r["log_mc"] - exact) if math.isfinite(exact) else math.nan
            ratio = f"{v:.6g}" if v < 1e6 else f"{v:.3e}"
        if "wmc_ratio_median" in r:
            wr = r["wmc_ratio_median"]
            wmc_cols = (f"{wr:.6g}" if wr < 1e6 else f"{wr:.3e}") + \
                       f" | {r['wmc_logerr_median']:.2e}"
        else:
            wmc_cols = "- | -"
        print(f"| {r['m']} | {r['D']} | {r['grounding']} | {r['method']} | "
              f"{r['artifact']} | {r['params']} | {fmt_mc(r['log_mc'])} | "
              f"{fmt_mc(exact)} | {ratio} | {err} | {wmc_cols} | {secs} |")


if __name__ == "__main__":
    main()
