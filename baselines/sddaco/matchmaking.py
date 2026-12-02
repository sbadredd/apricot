from __future__ import annotations

import random
from collections import defaultdict
from typing import TYPE_CHECKING, Literal, Optional

import networkx as nx

if TYPE_CHECKING:
    from .sddaco import SddFactor


Strategy = Literal["shared_vars", "random"]


def pair_factors(
    factors: list["SddFactor"],
    strategy: Strategy = "shared_vars",
    exact: bool = False,
    rng: Optional[random.Random] = None,
) -> list[list["SddFactor"]]:
    """Pair factors into matches of size 1 or 2.

    Args:
        factors: factors to pair.
        strategy: matchmaking strategy.
        exact: if True, use an exact maximum-weight matching (networkx). Otherwise
            use a scalable greedy heuristic. Only applies to "shared_vars".
        rng: random number generator (for "random" strategy and tie-breaking).
    """
    rng = rng or random.Random()
    if strategy == "random":
        return _pair_random(factors, rng)
    if strategy == "shared_vars":
        if exact:
            return _pair_shared_vars_exact(factors)
        return _pair_shared_vars_greedy(factors, rng)
    raise ValueError(f"Unknown matchmaking strategy: {strategy!r}")


def _pair_random(factors: list["SddFactor"], rng: random.Random) -> list[list["SddFactor"]]:
    order = list(range(len(factors)))
    rng.shuffle(order)
    matches: list[list["SddFactor"]] = []
    for i in range(0, len(order) - 1, 2):
        matches.append([factors[order[i]], factors[order[i + 1]]])
    if len(order) % 2 == 1:
        matches.append([factors[order[-1]]])
    return matches


def _pair_shared_vars_greedy(
    factors: list["SddFactor"], rng: random.Random
) -> list[list["SddFactor"]]:
    """Greedy heuristic.

    Builds a sparse score only over pairs that share at least one variable (via a
    var->factors inverted index), then greedily matches pairs in decreasing score.
    Leftover factors with no shared-variable partner are paired arbitrarily.
    """
    n = len(factors)
    var_to_factors: dict[int, list[int]] = defaultdict(list)
    for i, f in enumerate(factors):
        for v in f.vars:
            var_to_factors[v].append(i)

    pair_scores: dict[tuple[int, int], int] = {}
    for ids in var_to_factors.values():
        for a in range(len(ids)):
            i = ids[a]
            for b in range(a + 1, len(ids)):
                j = ids[b]
                key = (i, j) if i < j else (j, i)
                pair_scores[key] = pair_scores.get(key, 0) + 1

    sorted_pairs = sorted(pair_scores.items(), key=lambda kv: -kv[1])
    matched = [False] * n
    matches: list[list["SddFactor"]] = []
    for (i, j), _ in sorted_pairs:
        if matched[i] or matched[j]:
            continue
        matched[i] = matched[j] = True
        matches.append([factors[i], factors[j]])

    unmatched = [i for i in range(n) if not matched[i]]
    rng.shuffle(unmatched)
    for k in range(0, len(unmatched) - 1, 2):
        i, j = unmatched[k], unmatched[k + 1]
        matches.append([factors[i], factors[j]])
    if len(unmatched) % 2 == 1:
        matches.append([factors[unmatched[-1]]])
    return matches


def _pair_shared_vars_exact(factors: list["SddFactor"]) -> list[list["SddFactor"]]:
    """Exact maximum-weight matching on the shared-variable count graph.

    Warning: networkx max_weight_matching is ~O(n^3) and the graph construction is
    O(n^2). This only scales to a few hundred factors.
    """
    n = len(factors)
    G = nx.Graph()
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        for j in range(i + 1, n):
            cost = len(factors[i].vars & factors[j].vars)
            if cost > 0:
                G.add_edge(i, j, weight=cost)
    ind_matches = nx.max_weight_matching(G, maxcardinality=True)
    matched: set[int] = set()
    matches: list[list["SddFactor"]] = []
    for i, j in ind_matches:
        matches.append([factors[i], factors[j]])
        matched.add(i)
        matched.add(j)
    for i in range(n):
        if i not in matched:
            matches.append([factors[i]])
    return matches
