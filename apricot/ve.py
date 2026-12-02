"""Variable-elimination contraction: marginalise each latent as soon as it is closed.

The tree multiplier in `apricot.mult` pairs factors by *overlap* (`matchmaking="shared_vars"`)
and never marginalises anything mid-way: latents introduced to keep the initial clause
tensors small ride along as TT modes through every subsequent product, inflating both
operands for the rest of the tree. `apricot.mult`'s eager elimination fixes only the first
round -- it runs once, before any multiplication.

This module contracts the factors the way variable elimination would. At each step it
picks the pair whose merge *closes* the most latents (i.e. no other factor mentions them),
multiplies, and sums those latents out immediately. A latent that is closed never enters
another product, so the ranks it would have inflated are never paid for.

Only names read out with uniform weight may be listed as eliminable -- here the program's
latents, not the queried outputs or the inputs carrying image evidence.

Marginalisation is exact and rank-non-increasing, so the only approximation is the same
product rounding the tree multiplier already does.
"""

from __future__ import annotations

import itertools
import logging
from typing import Iterable, Optional

import torch
from symtt.ops import hround, hround_eliminate
from symtt.symbolic import SymTT, broadcast_factors

logger = logging.getLogger(__name__)


def _exact_gib(x: SymTT, y: SymTT) -> float:
    """Bytes the exact Hadamard product would need, from the two rank profiles.

    Core ``k`` of the product has shape ``(rA_k*rB_k, n_k, rA_{k+1}*rB_{k+1})``.
    """
    rx, ry, dims = x.tt.ranks, y.tt.ranks, x.tt.dims
    return (
        sum((rx[k] * ry[k]) * dims[k] * (rx[k + 1] * ry[k + 1]) for k in range(len(dims)))
        * 4
        / 2**30
    )


def _occurrences(factors: list[SymTT], names: set[str]) -> dict[str, set[int]]:
    """Map each eliminable name to the indices of the factors mentioning it."""
    occ: dict[str, set[int]] = {n: set() for n in names}
    for i, f in enumerate(factors):
        for n in f.names:
            if n in occ:
                occ[n].add(i)
    return {n: idxs for n, idxs in occ.items() if idxs}


def _sweep_singletons(
    factors: list[SymTT],
    eliminable: set[str],
    eps: float,
    rmax: int,
) -> list[SymTT]:
    """Sum out every eliminable name that already sits in exactly one factor.

    Exact and rank-non-increasing, so this is always worth doing and never needs a
    memory fallback.
    """
    occ = _occurrences(factors, eliminable)
    per_factor: dict[int, list[str]] = {}
    for n, idxs in occ.items():
        if len(idxs) == 1:
            per_factor.setdefault(next(iter(idxs)), []).append(n)
    if not per_factor:
        return factors
    out = list(factors)
    for i, names in per_factor.items():
        before = max(out[i].tt.ranks)
        # Never marginalise a factor away entirely -- `marginalize` returns a scalar then.
        if len(names) == len(out[i].names):
            names = names[:-1]
            if not names:
                continue
        out[i] = out[i].marginalize(names=names).round(eps=eps, rmax=rmax)
        logger.info(
            f"Closed {names} inside a single factor: rank {before} -> "
            f"{max(out[i].tt.ranks)}; scope={out[i].names}"
        )
    return out


def _merge(
    x: SymTT,
    y: SymTT,
    closed: list[str],
    eps: float,
    rmax: int,
    max_exact_gib: float,
    device: Optional[torch.device],
) -> tuple[SymTT, str]:
    """Multiply two broadcast factors and sum out the names they close."""
    gib = _exact_gib(x, y)
    if gib <= max_exact_gib:
        # Exact product first: `marginalize` is exact *and* rank-reducing, so rounding
        # after it is nearly free, whereas rounding first truncates while the latent
        # modes are still open -- the pathology this whole module exists to avoid.
        prod = SymTT(x.tt * y.tt, x.names)
        out = prod.marginalize(names=closed) if closed else prod
        return out.round(eps=eps, rmax=rmax), "exact"
    if closed:
        # Bounded memory: contract one closed mode *inside* the rounding sweep so the
        # truncations after its position target the marginalised tensor, then sum out
        # any remaining closed modes exactly.
        first = min(closed, key=lambda n: list(x.names).index(n))
        e = list(x.names).index(first)
        names_e = [n for n in x.names if n != first]
        out = SymTT(
            hround_eliminate(x.tt, y.tt, e, eps=eps, rmax=rmax, compute_device=device),
            names_e,
        )
        rest = [n for n in closed if n != first]
        if rest:
            out = out.marginalize(names=rest).round(eps=eps, rmax=rmax)
        return out, f"hround_eliminate (exact would need ~{gib:.1f} GiB)"
    return (
        SymTT(hround(x.tt, y.tt, eps=eps, rmax=rmax, compute_device=device), x.names),
        f"hround (exact would need ~{gib:.1f} GiB)",
    )


def ve_contract(
    factors: list[SymTT],
    var_order: list[str],
    eliminable: Iterable[str],
    reduce_to: int = 2,
    eps: float = 1e-6,
    rmax: int = 1024,
    max_exact_gib: float = 12.0,
    device: Optional[torch.device] = None,
    offload_to_cpu: bool = False,
) -> tuple[list[SymTT], list[str]]:
    """Contract ``factors`` down to ``reduce_to``, closing latents as early as possible.

    Returns ``(factors, var_order)`` with ``var_order`` pruned to the surviving names.

    Stopping at ``reduce_to`` rather than 1 is deliberate: the leftover latents are read
    out with uniform weight, so the final inner product sums them out anyway -- and that
    contraction is exact and virtually free in rank, whereas merging two factors to reach
    it costs a rounded product.
    """
    elim = {n for n in eliminable}
    factors = list(factors)
    factors = _sweep_singletons(factors, elim, eps, rmax)

    while len(factors) > reduce_to:
        occ = _occurrences(factors, elim)
        best = None
        for i, j in itertools.combinations(range(len(factors)), 2):
            pair = {i, j}
            closed = [n for n, idxs in occ.items() if idxs <= pair]
            # Prefer the merge that closes the most latents; break ties on the cheaper
            # product (rank growth is the product of the two factors' ranks).
            cost = max(factors[i].tt.ranks) * max(factors[j].tt.ranks)
            key = (-len(closed), cost)
            if best is None or key < best[0]:
                best = (key, i, j, closed)
        assert best is not None, "no pair to merge"
        _, i, j, closed = best

        x, y = broadcast_factors([factors[i].to(device), factors[j].to(device)], var_order)
        # `closed` was computed on the pre-broadcast scopes; broadcasting only adds
        # identity cores, so the names stay valid.
        r_pair = (max(x.tt.ranks), max(y.tt.ranks))
        out, how = _merge(x, y, closed, eps, rmax, max_exact_gib, device)
        if offload_to_cpu:
            out = out.to(torch.device("cpu"))
        logger.info(
            f"Merged ({r_pair[0]}x{r_pair[1]}) closing {closed or '[]'} -> rank "
            f"{max(out.tt.ranks)} via {how}; {len(factors)} -> {len(factors) - 1} factors; "
            f"scope={out.names}"
        )
        factors = [f for k, f in enumerate(factors) if k not in (i, j)] + [out]
        factors = _sweep_singletons(factors, elim, eps, rmax)

    still = {n for f in factors for n in f.names}
    var_order = [n for n in var_order if n in still]
    logger.info(f"VE contraction done: {len(factors)} factors, {len(var_order)} variables.")
    return factors, var_order


def ordered_contract(
    factors: list[SymTT],
    var_order: list[str],
    eliminable: Iterable[str],
    reduce_to: int = 2,
    eps: float = 1e-6,
    rmax: int = 1024,
    max_exact_gib: float = 12.0,
    device: Optional[torch.device] = None,
    offload_to_cpu: bool = False,
) -> tuple[list[SymTT], list[str]]:
    """Contract ``factors`` by sweeping ``var_order`` from left to right.

    Each factor is assigned to the last variable of its scope in ``var_order``. The factors
    sharing a last variable are multiplied together first, and these groups are then added
    one by one, in order, to a single running product. After adding the group of variable
    ``v``, the running product holds every factor whose scope lies entirely at or before
    ``v``. For all-different (CLEVR ``diff``) that is the constraint on a prefix of the
    objects, which needs no more rank at any cut than the final product. Merging unrelated
    factors instead creates intermediates that need far more rank than the result (24^4
    versus C(24, 4) at the middle cut of ``diff`` m=8), and truncating them discards
    information that later factors would have made redundant. For other programs the
    prefix bound is not guaranteed; measure.

    Eliminable names are summed out as soon as no other live factor mentions them, exactly
    as in :func:`ve_contract`. Stops once ``reduce_to`` factors remain.
    """
    elim = {n for n in eliminable}
    pos = {n: k for k, n in enumerate(var_order)}
    factors = _sweep_singletons(list(factors), elim, eps, rmax)
    pending = sorted(
        factors,
        key=lambda f: (max(pos[n] for n in f.names), min(pos[n] for n in f.names)),
    )
    last = [max(pos[n] for n in f.names) for f in pending]

    acc: Optional[SymTT] = None  # running product of finished groups
    group: Optional[SymTT] = None  # product of the current group so far
    group_key: Optional[int] = None

    def live() -> list[SymTT]:
        return [f for f in (acc, group) if f is not None] + pending

    def merge(x: SymTT, y: SymTT) -> SymTT:
        others = [f for f in live() if f is not x and f is not y]
        mentioned = {n for f in others for n in f.names}
        closed = [n for n in elim if n not in mentioned and (n in x.names or n in y.names)]
        xb, yb = broadcast_factors([x.to(device), y.to(device)], var_order)
        out, how = _merge(xb, yb, closed, eps, rmax, max_exact_gib, device)
        if offload_to_cpu:
            out = out.to(torch.device("cpu"))
        logger.info(
            f"Ordered merge ({max(xb.tt.ranks)}x{max(yb.tt.ranks)}) closing "
            f"{closed or '[]'} -> rank {max(out.tt.ranks)} via {how}; scope={out.names}"
        )
        return out

    while len(live()) > reduce_to and (pending or (acc is not None and group is not None)):
        if pending and (group is None or last[0] == group_key):
            f, key = pending.pop(0), last.pop(0)
            if group is None:
                group, group_key = f, key
            else:
                group = merge(group, f)
            continue
        # The current group is complete (or nothing is left to add to it): fold it in.
        if acc is None:
            acc, group, group_key = group, None, None
        else:
            acc, group, group_key = merge(acc, group), None, None
        survivors = _sweep_singletons(live(), elim, eps, rmax)
        acc, group = survivors[0], None
        pending = survivors[1:]

    factors = live()
    still = {n for f in factors for n in f.names}
    var_order = [n for n in var_order if n in still]
    logger.info(f"Ordered contraction done: {len(factors)} factors, {len(var_order)} variables.")
    return factors, var_order
