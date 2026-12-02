from __future__ import annotations

import random
from typing import Iterable, List, Optional, Sequence

import numpy as np
from scipy.sparse.linalg import eigsh
from tqdm import tqdm


def cost_sigma(
    order: Sequence[str],
    factors: Iterable[Iterable[str]],
    weights: Optional[Iterable[float]] = None,
) -> float:
    """
    Compute the total cost of an ordering based on gap lengths inside factors.

    For each factor f:
        gaplen_f = (max_position - min_position + 1) - |f|

    Total cost = sum_f weights[f] * gaplen_f.

    Args:
        order: A permutation of variable names.
        factors: Collection of factors, each a list or set of variables.
        weights: Optional weights for factors.

    Returns: Total weighted cost of the ordering.
    """
    position = {v: i for i, v in enumerate(order)}
    total_cost = 0.0
    weights = weights or [1.0] * len(factors)

    for f, w in zip(factors, weights):
        positions = sorted(position[v] for v in f)
        span = positions[-1] - positions[0] + 1
        gaplen = span - len(f)
        total_cost += w * gaplen

    return total_cost


def spectral_ordering(
    vars: Sequence[str],
    factors: Iterable[Iterable[str]],
    weights: Optional[Iterable[float]] = None,
) -> List[str]:
    """
    Compute a spectral seriation ordering using the Fiedler vector
    of the Laplacian of the weighted co-occurrence matrix.

    Args:
        vars: All variable names.
        factors: List of factors, each a collection of variables.
        weights: Optional weights for factors.

    Returns: Variables sorted by Fiedler vector ascending.
    """
    n = len(vars)
    index = {v: i for i, v in enumerate(vars)}
    W = np.zeros((n, n), dtype=float)
    weights = weights or [1.0] * len(factors)
    # Build co-occurrence matrix
    for f, w in zip(factors, weights):
        f_list = list(f)
        for i in range(len(f_list)):
            for j in range(i + 1, len(f_list)):
                a = index[f_list[i]]
                b = index[f_list[j]]
                W[a, b] += w
                W[b, a] += w

    # Laplacian
    D = np.diag(W.sum(axis=1))
    L = D - W

    # Compute Fiedler vector (2nd smallest eigenvalue)
    vals, vecs = eigsh(L, k=2, which="SM")
    fiedler = vecs[:, 1]

    return [v for _, v in sorted(zip(fiedler, vars))]


def greedy_refine(
    order: Sequence[str],
    factors: Iterable[Iterable[str]],
    weights: Optional[Iterable[float]] = None,
) -> List[str]:
    """
    Refine an ordering by repeatedly inserting each factor as a block
    at all possible positions, choosing the best cost each time.

    Args:
        order: Initial ordering.
        factors: Collection of factors.
        weights: Optional factor weights.

    Returns: Improved ordering after greedy block insertions.
    """
    order = order[:]  # copy

    # Sort factors by size (largest first)
    factors_sorted = sorted(factors, key=lambda f: -len(f))

    best_cost = cost_sigma(order, factors, weights)
    best_order = order[:]
    for f in factors_sorted:
        block = f[:]  # block of vars in factor f
        remaining = [v for v in best_order if v not in block]  # vars not in block

        for i in range(len(remaining) + 1):
            # try inserting block at all possible positions i
            candidate = remaining[:i] + block + remaining[i:]
            c = cost_sigma(candidate, factors, weights)
            if c < best_cost:
                best_cost = c
                best_order = candidate

    return best_order


def local_search(
    order: Sequence[str],
    factors: Iterable[Iterable[str]],
    weights: Optional[Iterable[float]] = None,
    max_iters: int = 2000,
    log_progress: bool = False,
    log_interval: int = 100,
) -> List[str]:
    """
    Local refinement using:
        - Adjacent swaps
        - Block moves (remove & reinsert a single element)

    Stops when no improvement is found or max_iters reached.

    Args:
        order : Starting ordering.
        factors: Factor list.
        weights: Optional factor weights.
        max_iters: Maximum number of improvement attempts.

    Returns: Locally optimized ordering.
    """
    best = order[:]
    best_cost = cost_sigma(best, factors, weights)

    improved = True
    it = 0

    with tqdm(
        total=max_iters, desc=f"Best cost: {best_cost:.4f}", disable=not log_progress
    ) as pbar:
        while improved and it < max_iters:
            improved = False
            it += 1

            # Update progress bar
            if log_progress:
                if it % log_interval == 0:
                    pbar.set_description(f"Best cost: {best_cost:.4f}")
                pbar.update(1)

            # ---- Adjacent swaps ----
            for i in range(len(best) - 1):
                candidate = best[:]
                candidate[i], candidate[i + 1] = candidate[i + 1], candidate[i]
                c = cost_sigma(candidate, factors, weights)
                if c < best_cost:
                    best = candidate
                    best_cost = c
                    improved = True
                    break
            if improved:
                continue

            # ---- Single-element block move ----
            for i in range(len(best)):
                val = best[i]
                rest = best[:i] + best[i + 1 :]
                for j in range(len(rest) + 1):
                    candidate = rest[:j] + [val] + rest[j:]
                    c = cost_sigma(candidate, factors, weights)
                    if c < best_cost:
                        best = candidate
                        best_cost = c
                        improved = True
                        break
                if improved:
                    break
    return best


def solve(
    vars: Sequence[str],
    factor_scopes: Iterable[Iterable[str]],
    weights: Optional[Iterable[float]] = None,
    use_spectral: bool = True,
    use_greedy: bool = True,
    use_local: bool = True,
) -> List[str]:
    """
    Run the variable ordering pipeline:
        spectral → greedy → local search
    (each step optional via flags)

    Args:
        vars: Variables to be ordered.
        factor_scopes: Collection of factor scopes.
        weights: Optional factor weights.
        use_spectral: If True, start from spectral ordering.
        use_greedy: If True, perform greedy refinement.
        use_local: If True, run local search refinement.

    Returns: Final variable ordering.
    """
    if use_spectral:
        order = spectral_ordering(vars, factor_scopes, weights)
    else:
        order = list(vars)
        random.shuffle(order)

    if use_greedy:
        order = greedy_refine(order, factor_scopes, weights)

    if use_local:
        order = local_search(order, factor_scopes, weights)

    return order
