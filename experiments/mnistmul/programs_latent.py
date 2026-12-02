"""MNISTMul ``latent`` program: partial-product (``P_ij``) **and** running-sum latents.

The ``carry`` formulation (:mod:`programs_carry`) leaves ``z_k = sum_{i+j=k} A_i B_j``
as *notation*: it expands inline inside a single clause factor whose scope is *all* the
input digits at that position. The middle clause therefore touches all ``2N`` inputs and
is essentially incompressible (exact TT-rank 1620 at N=2; and its dense form is
~10^{2N}, so it cannot even be built for N>=3).

This module makes the intermediate quantities into **real latent variables**, so no
factor is wide:

* ``p{i}_{j}``  — the partial product ``P_ij = A_i * B_j`` (domain 0..81), tied to its two
  inputs by a tiny factor ``[P_ij == A_i * B_j]``.
* ``s{k}_{L}`` — running sums of a position's partial products, built as a *chain*
  ``s{k}_2 = P_0 + P_1``, ``s{k}_L = s{k}_{L-1} + P_{L-1}`` (bond = partial-sum range,
  O(N*81)). The last one is ``S_k = z_k``.
* the carry clause ``[S_k + C_{k-1} == Y_k + 10 C_k]`` now ranges over the single small
  variable ``S_k`` instead of all inputs.

Same distribution over ``Y`` as the ``carry`` formulation; only the factor-graph
*structure* differs. During compilation, once the factors mentioning them are
multiplied, these latents can be contracted and eliminated (``contraction=ve``).
"""

from __future__ import annotations

import torch
from symtt.symbolic import SymTensor

from apricot.programs import CallableProgram
from experiments.mnistmul.domains import (
    acc_values,
    carry_values,
    digit_values,
    product_values,
)
from experiments.mnistmul.programs import (
    a_varname,
    b_varname,
    c_varname,
    carry_domains,
    partial_sum_pairs,
    reference_forward,
    y_varname,
)

PROD_DOMAIN = 82  # unpruned analytic range of A_i * B_j; see domains.py for the pruned set


def pp_varname(i: int, j: int) -> str:
    """Name of the partial product ``P_ij = A_i * B_j``."""
    return f"p{i}_{j}"


def sum_varname(k: int, level: int) -> str:
    """Name of the running sum at position ``k`` after adding ``level`` partial products."""
    return f"s{k}_{level}"


def var_values(N: int) -> dict[str, list[int]]:
    """The value list of every variable; ``index t`` of a mode encodes ``values[t]``."""
    carry_domains(N)
    vals: dict[str, list[int]] = {}
    for i in range(N):
        vals[a_varname(i)] = list(digit_values())
        vals[b_varname(i)] = list(digit_values())
    for i in range(N):
        for j in range(N):
            vals[pp_varname(i, j)] = list(product_values())
    for k in range(2 * N - 1):
        terms = partial_sum_pairs(k, N)
        for level in range(2, len(terms) + 1):
            vals[sum_varname(k, level)] = list(acc_values(level))
    for k in range(2 * N):
        vals[y_varname(k)] = list(digit_values())
    for k in range(2 * N - 1):
        vals[c_varname(k)] = list(carry_values(k, N))
    return vals


def sum_var_and_domain(k: int, N: int) -> tuple[str, int]:
    """Name and (pruned) domain size of the variable carrying ``S_k = z_k``."""
    terms = partial_sum_pairs(k, N)
    m = len(terms)
    if m == 1:
        return pp_varname(*terms[0]), len(product_values())
    return sum_varname(k, m), len(acc_values(m))


# ---------------------------------------------------------------------------
# Programs (evaluated on *index* assignments; they map indices through value lists)
# ---------------------------------------------------------------------------
class EqProduct(CallableProgram):
    def __init__(self, a: str, b: str, p: str, vals: dict[str, list[int]]):
        self.a, self.b, self.p, self.vals = a, b, p, vals

    def __call__(self, asg: dict[str, int]) -> bool:
        v = self.vals
        return v[self.p][asg[self.p]] == v[self.a][asg[self.a]] * v[self.b][asg[self.b]]


class EqSum(CallableProgram):
    def __init__(self, x: str, y: str, z: str, vals: dict[str, list[int]]):
        self.x, self.y, self.z, self.vals = x, y, z, vals

    def __call__(self, asg: dict[str, int]) -> bool:
        v = self.vals
        return v[self.z][asg[self.z]] == v[self.x][asg[self.x]] + v[self.y][asg[self.y]]


class RefinedCarryClause(CallableProgram):
    """``S + C_in == Y + 10 C_out`` where absent operands (``None``) contribute 0."""

    def __init__(self, s, c_in, y, c_out, vals: dict[str, list[int]]):
        self.s, self.c_in, self.y, self.c_out, self.vals = s, c_in, y, c_out, vals

    def __call__(self, asg: dict[str, int]) -> bool:
        v = self.vals
        s = v[self.s][asg[self.s]] if self.s is not None else 0
        c_in = v[self.c_in][asg[self.c_in]] if self.c_in is not None else 0
        c_out = v[self.c_out][asg[self.c_out]] if self.c_out is not None else 0
        return s + c_in == v[self.y][asg[self.y]] + 10 * c_out


# ---------------------------------------------------------------------------
# Factor (truth-table) construction
# ---------------------------------------------------------------------------
def _indicator(names: list[str], value_lists: list[list[int]], fn) -> torch.Tensor:
    """Boolean truth table over ``names``; grids hold *values*, axes are indices."""
    n = len(names)
    grids: dict[str, torch.Tensor] = {}
    for idx, name in enumerate(names):
        shape = [1] * n
        shape[idx] = len(value_lists[idx])
        grids[name] = torch.tensor(value_lists[idx]).reshape(shape)
    dims = [len(v) for v in value_lists]
    return fn(grids).expand(dims).contiguous()


def _product_factor(i: int, j: int, vals: dict[str, list[int]]) -> SymTensor:
    a, b, p = a_varname(i), b_varname(j), pp_varname(i, j)
    names = [a, b, p]
    t = _indicator(names, [vals[n] for n in names], lambda g: g[p] == g[a] * g[b])
    return SymTensor(t, names, desc=f"prod_{i}_{j}")


def _add_factor(x: str, y: str, z: str, vals: dict[str, list[int]]) -> SymTensor:
    names = [x, y, z]
    t = _indicator(names, [vals[n] for n in names], lambda g: g[z] == g[x] + g[y])
    return SymTensor(t, names, desc=f"add_{z}")


def _carry_factor(k: int, N: int, s_var: str, vals: dict[str, list[int]]) -> SymTensor:
    c_in = c_varname(k - 1) if k >= 1 else None
    y = y_varname(k)
    c_out = c_varname(k) if k <= 2 * N - 2 else None
    names = [s_var] + ([c_in] if c_in else []) + [y] + ([c_out] if c_out else [])

    def fn(g):
        lhs = g[s_var] + (g[c_in] if c_in is not None else 0)
        rhs = g[y] + 10 * (g[c_out] if c_out is not None else 0)
        return lhs == rhs

    t = _indicator(names, [vals[n] for n in names], fn)
    return SymTensor(t, names, desc=f"carry_{k}")


def _top_factor(N: int, vals: dict[str, list[int]]) -> SymTensor:
    """Top clause ``k = 2N-1``: ``C_{2N-2} == Y_{2N-1}`` (no partial sum)."""
    c, y = c_varname(2 * N - 2), y_varname(2 * N - 1)
    names = [c, y]
    t = _indicator(names, [vals[n] for n in names], lambda g: g[c] == g[y])
    return SymTensor(t, names, desc="carry_top")


def get_factors(N: int) -> list[SymTensor]:
    """Return the ``latent`` factor set (products, running-sum chains, carry clauses).

    Latent modes are pruned to their reachable values (see ``var_values`` / ``domains.py``).
    """
    vals = var_values(N)
    factors: list[SymTensor] = []
    for i in range(N):
        for j in range(N):
            factors.append(_product_factor(i, j, vals))
    for k in range(2 * N):
        if k <= 2 * N - 2:
            terms = partial_sum_pairs(k, N)
            m = len(terms)
            if m == 1:
                s_var = pp_varname(*terms[0])
            else:
                for level in range(2, m + 1):
                    z = sum_varname(k, level)
                    x = pp_varname(*terms[0]) if level == 2 else sum_varname(k, level - 1)
                    y = pp_varname(*terms[level - 1])
                    factors.append(_add_factor(x, y, z, vals))
                s_var = sum_varname(k, m)
            factors.append(_carry_factor(k, N, s_var, vals))
        else:
            factors.append(_top_factor(N, vals))
    return factors


def var_domains(N: int) -> dict[str, int]:
    """Domain size of every variable (pruned), for building ``named_probs``."""
    return {n: len(v) for n, v in var_values(N).items()}


def latent_domains(N: int) -> dict[str, int]:
    """Non-input variable domains (products, sums, outputs, carries)."""
    return {n: d for n, d in var_domains(N).items() if n[0] not in ("a", "b")}


def assignment_from_digits(a_digits: list[int], b_digits: list[int]) -> dict[str, int]:
    """Full consistent assignment as **mode indices** (not raw values).

    Indices are what apricot evaluates programs on, and after pruning index != value.
    """
    N = len(a_digits)
    vals = var_values(N)
    raw: dict[str, int] = {}
    for i in range(N):
        raw[a_varname(i)] = a_digits[i]
        raw[b_varname(i)] = b_digits[i]
    for i in range(N):
        for j in range(N):
            raw[pp_varname(i, j)] = a_digits[i] * b_digits[j]
    for k in range(2 * N - 1):
        terms = partial_sum_pairs(k, N)
        if len(terms) >= 2:
            acc = raw[pp_varname(*terms[0])]
            for level in range(2, len(terms) + 1):
                acc = acc + raw[pp_varname(*terms[level - 1])]
                raw[sum_varname(k, level)] = acc
    y, c = reference_forward(a_digits, b_digits)
    for k in range(2 * N):
        raw[y_varname(k)] = y[k]
    for k in range(2 * N - 1):
        raw[c_varname(k)] = c[k]
    return {n: vals[n].index(v) for n, v in raw.items()}


def count_violated(asg: dict[str, int], factors: list[SymTensor]) -> int:
    """Number of factors violated by a full assignment (0 iff it is consistent)."""
    return sum(0 if bool(f(**{n: asg[n] for n in f.names})) else 1 for f in factors)
