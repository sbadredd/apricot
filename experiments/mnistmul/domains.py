"""Reachable-value domains for the MNISTMul latents — shared by every encoding.

Both the tensor programs (``programs_*.py``) and the CNF encoding (``cnf.py``) import
their domains from here, so the two can never drift apart again.

Why prune
---------
A latent's mode only needs the values it can actually take. ``A_i * B_j`` attains just
**37** of the 82 integers in ``[0, 81]`` (11 is not a product of two digits, and so on),
and the running sums are similarly sparse (134 of 163, 215 of 244). The unreachable
slices are all-zero, so dropping them leaves the distribution over ``Y`` unchanged.

The analytic bound (``81 * m + 1``) and the reachable set are *both* sound
over-approximations of a latent's true range — pruning is simply the tighter of the two,
obtained by reachable-set propagation instead of interval arithmetic. It is not a
method-specific trick: it speeds up d4 by ~10x (34.3s -> 3.4s at N=2) and shrinks the
tensor programs by ~3.2x. What *would* be unfair is applying it to one encoding and not
another, which is why everything imports from this module.

Caveat: exact reachability is cheap here only because the relations are functional and
low-arity. For arbitrary programs it can be as hard as the inference itself; there one
falls back to the interval bound and says so.

Note
----
With pruning a latent's tensor **index** is no longer its **value**. Programs therefore
carry their value lists and map index -> value, because apricot evaluates programs on index
assignments (beam-search samples; see ``apricot/mult_recorder.py``).
"""

from __future__ import annotations

from functools import lru_cache

from experiments.mnistmul.programs import (
    DIGIT_DOMAIN,
    carry_domains,
    partial_sum_pairs,
    reference_forward,
)


@lru_cache(maxsize=None)
def digit_values() -> tuple[int, ...]:
    """Values of an input or output digit: ``0..9`` (nothing to prune)."""
    return tuple(range(DIGIT_DOMAIN))


@lru_cache(maxsize=None)
def product_values() -> tuple[int, ...]:
    """Attainable values of ``A_i * B_j`` — 37 of the 82 integers in ``[0, 81]``."""
    return tuple(sorted({x * y for x in range(DIGIT_DOMAIN) for y in range(DIGIT_DOMAIN)}))


@lru_cache(maxsize=None)
def acc_values(level: int) -> tuple[int, ...]:
    """Attainable values of a sum of ``level`` partial products (134 for 2, 215 for 3)."""
    vals = product_values()
    acc = vals
    for _ in range(level - 1):
        acc = tuple(sorted({u + v for u in acc for v in vals}))
    return acc


def position_sum_values(k: int, N: int) -> tuple[int, ...]:
    """Attainable values of the positional sum ``S_k = sum_{i+j=k} A_i B_j``."""
    return acc_values(len(partial_sum_pairs(k, N)))


@lru_cache(maxsize=None)
def carry_values(k: int, N: int) -> tuple[int, ...]:
    """Carry values of ``C_k``.

    Uses the analytic bound from :func:`programs.carry_domains`. It is tight at every
    position we have checked except ``C_2`` at ``N=3`` (27 declared vs 26 reachable), so
    the slack is negligible; :func:`reachable_carry_values` computes the exact set by
    enumeration when that matters.
    """
    return tuple(range(carry_domains(N)[k]))


def reachable_carry_values(N: int, limit: int | None = None) -> list[tuple[int, ...]]:
    """Exact reachable carry sets, by enumerating input pairs.

    Only tractable for small ``N`` (``10**(2N)`` pairs); ``limit`` samples instead.
    Provided to audit how loose :func:`carry_values`' analytic bound is.
    """
    import itertools
    import random

    combos: list[tuple[int, ...]] = list(itertools.product(range(10), repeat=2 * N))
    if limit is not None and len(combos) > limit:
        combos = random.Random(0).sample(combos, limit)
    seen: list[set[int]] = [set() for _ in range(2 * N - 1)]
    for combo in combos:
        _, carries = reference_forward(list(combo[:N]), list(combo[N:]))
        for idx, value in enumerate(carries):
            seen[idx].add(value)
    return [tuple(sorted(s)) for s in seen]
