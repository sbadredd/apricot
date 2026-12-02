"""MNISTMul ``carry`` program: the carries are the only latents.

The monolithic relation ``A * B = Y`` is one clause of size ``|A||B||Y| ~ 10^(4N)``,
infeasible from ``N = 3``. Decomposing it per output position ``k``,

    sum_{i+j=k} A_i B_j + C_{k-1} = Y_k + 10 C_k,

introduces the carry latents ``C_k`` and yields ``2N`` clauses. The positional sum
``z_k = sum_{i+j=k} A_i B_j`` stays *notation*: it is inlined into clause ``k``, whose
scope is therefore **all** ``2 m_k`` input digits at that position plus the carry/digit
block. That keeps the factor count minimal (``K = 2N``) and the latent count minimal,
but the middle clause's dense table is ``~10^(2N)`` and cannot be built for ``N >= 3``.

Nothing here is prunable: every variable is a digit or a carry, both already tight.

See :mod:`programs_latent` for the factorization that trades this wide clause for extra
latent variables (``P_ij``, running sums) with drastically smaller scopes.
"""

from __future__ import annotations

from symtt.symbolic import SymTensor

from experiments.mnistmul.domains import carry_values, digit_values
from experiments.mnistmul.programs import (
    MulClauseProgram,
    _clause_truth_table,
    a_varname,
    b_varname,
    c_varname,
    carry_domains,
    reference_forward,
    y_varname,
)


def get_factors(N: int) -> list[SymTensor]:
    """One boolean factor per output-digit clause ``k = 0..2N-1``."""
    carry_dims = carry_domains(N)
    factors: list[SymTensor] = []
    for k in range(2 * N):
        prog = MulClauseProgram(k, N)
        table = _clause_truth_table(prog, carry_dims)
        factors.append(SymTensor(table, prog.scope(), desc=f"mul_clause_{k}"))
    return factors


def var_values(N: int) -> dict[str, list[int]]:
    """Value list of every variable (index == value here; nothing is pruned)."""
    vals: dict[str, list[int]] = {}
    for i in range(N):
        vals[a_varname(i)] = list(digit_values())
        vals[b_varname(i)] = list(digit_values())
    for k in range(2 * N):
        vals[y_varname(k)] = list(digit_values())
    for k in range(2 * N - 1):
        vals[c_varname(k)] = list(carry_values(k, N))
    return vals


def var_domains(N: int) -> dict[str, int]:
    return {n: len(v) for n, v in var_values(N).items()}


def latent_domains(N: int) -> dict[str, int]:
    """Non-input variables (outputs and carries) — fed all-ones in ``named_probs``."""
    return {n: d for n, d in var_domains(N).items() if n[0] not in ("a", "b")}


def assignment_from_digits(a_digits: list[int], b_digits: list[int]) -> dict[str, int]:
    """Full consistent assignment (index == value for this program)."""
    N = len(a_digits)
    asg: dict[str, int] = {}
    for i in range(N):
        asg[a_varname(i)] = a_digits[i]
        asg[b_varname(i)] = b_digits[i]
    y, c = reference_forward(a_digits, b_digits)
    for k in range(2 * N):
        asg[y_varname(k)] = y[k]
    for k in range(2 * N - 1):
        asg[c_varname(k)] = c[k]
    return asg


def count_violated(asg: dict[str, int], factors: list[SymTensor]) -> int:
    """Number of factors violated by a full assignment (0 iff it is consistent)."""
    return sum(0 if bool(f(**{n: asg[n] for n in f.names})) else 1 for f in factors)
