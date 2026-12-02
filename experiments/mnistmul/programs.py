"""Factor programs for the MNISTMul task.

The task: two numbers ``A`` and ``B`` of ``N`` MNIST digits each are given as input.
An MNIST network predicts latent digit distributions for the ``2N`` input images,
and the rules of long multiplication derive a distribution over the ``2N``-digit
output number ``Y = A * B``.

We use the encoding described in ``experiments/mnistmul/README.md``:

* Input digits ``A_i`` (coefficient of ``10^i``) and ``B_j`` (coefficient of ``10^j``),
  ``i, j in {0, ..., N-1}``, each with domain ``{0, ..., 9}``.
* Output digits ``Y_k`` (coefficient of ``10^k``), ``k in {0, ..., 2N-1}``, domain ``{0, ..., 9}``.
* Carry variables ``C_k``, ``k in {0, ..., 2N-2}``.

The partial sums are ``z_k = sum_{i+j=k} A_i B_j`` and every output digit is fixed by
a local relation between the partial sum, the incoming carry, the digit and the
outgoing carry::

    z_k + C_{k-1} = Y_k + 10 * C_k        (k = 0, ..., 2N-1)

with the conventions ``z_k = 0`` for ``k >= 2N-1``, ``C_{-1} = 0`` and ``C_{2N-1} = 0``.
There is one factor (clause) per output digit ``k``.

In the WMC framework each variable is fed a probability vector at evaluation time:
* ``a{i}``/``b{j}``: the MNIST network softmax over the 10 digit classes,
* ``y{k}``: a one-hot of the observed output digit (the supervision signal),
* ``c{k}``: an all-ones vector so the carry is marginalized (summed) out.
"""

from __future__ import annotations

import string

import torch
from symtt.symbolic import SymTensor

from apricot.programs import CallableProgram

DIGIT_DOMAIN = 10  # domain of every A_i, B_j and Y_k variable


# ---------------------------------------------------------------------------
# Variable naming
# ---------------------------------------------------------------------------
def a_varname(i: int) -> str:
    """Name of input digit ``A_i`` (coefficient of ``10^i`` of the first number)."""
    return f"a{i}"


def b_varname(j: int) -> str:
    """Name of input digit ``B_j`` (coefficient of ``10^j`` of the second number)."""
    return f"b{j}"


def y_varname(k: int) -> str:
    """Name of output digit ``Y_k`` (coefficient of ``10^k`` of the product)."""
    return f"y{k}"


def c_varname(k: int) -> str:
    """Name of carry variable ``C_k``."""
    return f"c{k}"


# ---------------------------------------------------------------------------
# Task geometry: partial sums and carry domains
# ---------------------------------------------------------------------------
def partial_sum_pairs(k: int, N: int) -> list[tuple[int, int]]:
    """Return the ``(i, j)`` pairs with ``i + j = k`` and ``0 <= i, j <= N-1``.

    These index the terms ``A_i * B_j`` of the partial sum ``z_k``.
    """
    return [(i, k - i) for i in range(N) if 0 <= k - i <= N - 1]


def num_output_digits(N: int) -> int:
    """The product of two ``N``-digit numbers has at most ``2N`` digits."""
    return 2 * N


def carry_maxes(N: int) -> list[int]:
    """Provably-safe upper bound on each carry ``C_0, ..., C_{2N-2}``.

    Uses the monotone recurrence ``C_k^max = floor((z_k^max + C_{k-1}^max) / 10)``
    with ``z_k^max = 81 * (#terms of z_k)`` and ``C_{-1}^max = 0``. Since ``floor`` is
    monotone and each ``z_k <= z_k^max``, the true carry never exceeds this bound
    (one shows by induction ``C_k <= 9N``). Returns a list of length ``2N-1``.
    """
    maxes: list[int] = []
    prev = 0
    for k in range(2 * N - 1):  # C_0 .. C_{2N-2}
        z_max = 81 * len(partial_sum_pairs(k, N))
        cur = (z_max + prev) // 10
        maxes.append(cur)
        prev = cur
    return maxes


def carry_domains(N: int) -> list[int]:
    """Domain size (max value + 1) of each carry ``C_0, ..., C_{2N-2}``."""
    return [m + 1 for m in carry_maxes(N)]


def _var_domain(name: str, N: int, carry_dims: list[int]) -> int:
    """Domain size of a variable given its name."""
    if name.startswith("c"):
        return carry_dims[int(name[1:])]
    return DIGIT_DOMAIN


def input_varnames(N: int) -> list[str]:
    """Latent input-digit variable names ``a0..a_{N-1}, b0..b_{N-1}`` (the MNIST digits)."""
    return [a_varname(i) for i in range(N)] + [b_varname(j) for j in range(N)]


def output_varnames(N: int) -> list[str]:
    """Output-digit variable names ``y0..y_{2N-1}``."""
    return [y_varname(k) for k in range(2 * N)]


def carry_varnames(N: int) -> list[str]:
    """Carry variable names ``c0..c_{2N-2}``."""
    return [c_varname(k) for k in range(2 * N - 1)]


def all_varnames(N: int) -> list[str]:
    """Every variable name in the program (inputs, outputs, carries)."""
    return input_varnames(N) + output_varnames(N) + carry_varnames(N)


# ---------------------------------------------------------------------------
# Clause program
# ---------------------------------------------------------------------------
class MulClauseProgram(CallableProgram):
    """Program for the ``k``-th long-multiplication clause.

    Encodes ``z_k + C_{k-1} = Y_k + 10 * C_k`` with the boundary conventions
    (no incoming carry for ``k = 0``, no outgoing carry for ``k = 2N-1``).
    """

    def __init__(self, k: int, N: int):
        self.k = k
        self.N = N
        self.pairs = partial_sum_pairs(k, N)
        self.c_in = c_varname(k - 1) if k >= 1 else None
        self.y = y_varname(k)
        self.c_out = c_varname(k) if k <= 2 * N - 2 else None

    def scope(self) -> list[str]:
        """Ordered list of variable names in this clause's scope."""
        names: list[str] = [a_varname(i) for (i, _) in self.pairs]
        names += [b_varname(j) for (_, j) in self.pairs]
        if self.c_in is not None:
            names.append(self.c_in)
        names.append(self.y)
        if self.c_out is not None:
            names.append(self.c_out)
        return names

    def __call__(self, assignment: dict[str, int]) -> bool:
        z = sum(
            assignment[a_varname(i)] * assignment[b_varname(j)] for (i, j) in self.pairs
        )
        lhs = z + (assignment[self.c_in] if self.c_in is not None else 0)
        rhs = assignment[self.y] + 10 * (
            assignment[self.c_out] if self.c_out is not None else 0
        )
        return lhs == rhs


def _clause_truth_table(prog: MulClauseProgram, carry_dims: list[int]) -> torch.Tensor:
    """Vectorized boolean truth table for a clause, in the order of ``prog.scope()``."""
    names = prog.scope()
    dims = [_var_domain(name, prog.N, carry_dims) for name in names]
    n = len(names)
    grids: dict[str, torch.Tensor] = {}
    for idx, name in enumerate(names):
        shape = [1] * n
        shape[idx] = dims[idx]
        grids[name] = torch.arange(dims[idx]).reshape(shape)

    z = torch.zeros(1, dtype=torch.long)
    for (i, j) in prog.pairs:
        z = z + grids[a_varname(i)] * grids[b_varname(j)]
    lhs = z + (grids[prog.c_in] if prog.c_in is not None else 0)
    rhs = grids[prog.y] + 10 * (grids[prog.c_out] if prog.c_out is not None else 0)
    return (lhs == rhs).expand(dims).contiguous()


def get_constraints_factors(N: int) -> list[SymTensor]:
    """Return one boolean ``SymTensor`` factor per output-digit clause ``k=0..2N-1``."""
    carry_dims = carry_domains(N)
    factors: list[SymTensor] = []
    for k in range(2 * N):
        prog = MulClauseProgram(k, N)
        table = _clause_truth_table(prog, carry_dims)
        factors.append(
            SymTensor(table, prog.scope(), desc=f"mul_clause_{k}")
        )
    return factors


# ---------------------------------------------------------------------------
# Reference (non-WMC) helpers, used for tests and for building supervision
# ---------------------------------------------------------------------------
def number_to_digits(x: int, num_digits: int) -> list[int]:
    """Least-significant-digit-first base-10 representation of ``x``."""
    digits = []
    for _ in range(num_digits):
        digits.append(x % 10)
        x //= 10
    assert x == 0, "number does not fit in the requested number of digits"
    return digits


def digits_to_number(digits: list[int]) -> int:
    """Inverse of :func:`number_to_digits` (least-significant first)."""
    return sum(d * (10**k) for k, d in enumerate(digits))


def reference_forward(
    a_digits: list[int], b_digits: list[int]
) -> tuple[list[int], list[int]]:
    """Run long multiplication, returning the output digits and carries.

    ``a_digits``/``b_digits`` are least-significant-first of length ``N``. Returns
    ``(y, c)`` where ``y`` has length ``2N`` (``Y_0..Y_{2N-1}``) and ``c`` has length
    ``2N-1`` (``C_0..C_{2N-2}``).
    """
    N = len(a_digits)
    assert len(b_digits) == N
    y = [0] * (2 * N)
    c = [0] * (2 * N - 1)
    carry_in = 0
    for k in range(2 * N):
        z = sum(
            a_digits[i] * b_digits[k - i]
            for i in range(N)
            if 0 <= k - i <= N - 1
        )
        total = z + carry_in
        y[k] = total % 10
        carry_out = total // 10
        if k <= 2 * N - 2:
            c[k] = carry_out
        carry_in = carry_out
    assert carry_in == 0, "leftover carry — product does not fit in 2N digits"
    return y, c


def assignment_from_digits(a_digits: list[int], b_digits: list[int]) -> dict[str, int]:
    """Build a full variable assignment (a, b, y, c) from the input digits."""
    N = len(a_digits)
    y, c = reference_forward(a_digits, b_digits)
    assignment: dict[str, int] = {}
    for i in range(N):
        assignment[a_varname(i)] = a_digits[i]
        assignment[b_varname(i)] = b_digits[i]
    for k in range(2 * N):
        assignment[y_varname(k)] = y[k]
    for k in range(2 * N - 1):
        assignment[c_varname(k)] = c[k]
    return assignment


def count_violated_constraints(assignment: dict[str, int], N: int) -> int:
    """Number of clauses violated by a full assignment (0 iff it is consistent)."""
    return sum(
        0 if MulClauseProgram(k, N)(assignment) else 1 for k in range(2 * N)
    )


# ---------------------------------------------------------------------------
# Dense WMC (reference semantics shared by the apricot/fuzzy scripts)
# ---------------------------------------------------------------------------
_EINSUM_LETTERS = "ijklmnopqrstuvwxyz"


def dense_factor_wmc(
    factor: SymTensor,
    named_probs: dict[str, torch.Tensor],
    keep_name: str | None = None,
) -> torch.Tensor:
    """Weighted model count of a single factor by direct einsum over its scope.

    ``named_probs[name]`` has shape ``(batch, domain)``. With ``keep_name=None`` returns
    shape ``(batch,)`` (fully marginalized). With ``keep_name`` set, that variable's axis
    is kept (and it is *not* weighted by any prob), returning ``(batch, domain_keep)`` —
    i.e. the per-factor marginal of ``keep_name``. Mirrors ``main_fuzzy``'s einsum.
    """
    names = list(factor.names)
    assert len(names) <= len(_EINSUM_LETTERS), "factor arity exceeds letter pool"
    factor_sub = _EINSUM_LETTERS[: len(names)]
    if keep_name is None:
        contracted = names
        out_sub = "b"
    else:
        keep_idx = names.index(keep_name)
        contracted = [n for i, n in enumerate(names) if i != keep_idx]
        out_sub = "b" + factor_sub[keep_idx]
    contracted_sub = [factor_sub[names.index(n)] for n in contracted]
    prob_sub = ",".join(f"b{c}" for c in contracted_sub)
    eq = f"{factor_sub}" + ("," + prob_sub if prob_sub else "") + f"->{out_sub}"
    operands = [factor.tensor.to(torch.float32)] + [named_probs[n] for n in contracted]
    return torch.einsum(eq, *operands)


def fuzzy_output_marginals(
    factors: list[SymTensor],
    named_probs: dict[str, torch.Tensor],
    N: int,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Fuzzy per-factor renormalized marginals ``p(Y_k | inputs)``, shape ``(batch, 2N, 10)``.

    Each output digit ``Y_k`` appears in exactly one factor (clause ``k``); its marginal
    is that factor's WMC with the (adjacent) carries marginalized locally, renormalized
    over the 10 classes. This is the *biased* fuzzy estimate — see the README: the local
    carry marginalization severs the carry chain (option 1).
    """
    # Each output digit Y_k appears in exactly one factor (carry: clause k; else the
    # carry clause for position k). Locate it by name so this works for both programs.
    y_factor: dict[str, SymTensor] = {}
    for f in factors:
        for name in f.names:
            if name.startswith("y"):
                y_factor[name] = f
    per_digit: list[torch.Tensor] = []
    for k in range(2 * N):
        f = y_factor[y_varname(k)]
        g = dense_factor_wmc(f, named_probs, keep_name=y_varname(k))  # (B, 10)
        per_digit.append(g / g.sum(dim=-1, keepdim=True).clamp(min=eps))
    return torch.stack(per_digit, dim=1)


def base_latent_domains(N: int) -> dict[str, int]:
    """Non-input variable domains for the base program (outputs + carries)."""
    carry_dims = carry_domains(N)
    d = {y_varname(k): DIGIT_DOMAIN for k in range(2 * N)}
    d.update({c_varname(k): carry_dims[k] for k in range(2 * N - 1)})
    return d


def dense_program_log_wmc(
    factors: list[SymTensor], named_probs: dict[str, torch.Tensor], eps: float = 1e-12
) -> torch.Tensor:
    """Log of the *product* of per-factor WMCs (the fuzzy / product-t-norm WMC).

    This is what a fuzzy baseline computes. It is only an approximation of the true
    joint WMC whenever factors share variables that are marginalized (here the carries
    ``C_k`` are shared by adjacent clauses), because each factor sums over the shared
    variable independently. Use :func:`dense_joint_wmc` for the exact semantics.
    """
    log = None
    for f in factors:
        w = dense_factor_wmc(f, named_probs).clamp(min=eps).log()
        log = w if log is None else log + w
    return log


def dense_joint_wmc(
    factors: list[SymTensor],
    named_probs: dict[str, torch.Tensor],
    keep_name: str | None = None,
) -> torch.Tensor:
    """Exact joint WMC: contract *all* factors and prob vectors in a single einsum.

    Shared variables are contracted once (not per factor), so this is the true
    ``sum_{assignment} prod_k factor_k(assignment) prod_v p_v(assignment_v)`` — the
    quantity apricot compiles. Only feasible for small ``N`` (dense), used for testing.
    With ``keep_name`` set, that variable's axis is kept unweighted, yielding the exact
    joint marginal ``(batch, domain_keep)``; otherwise returns ``(batch,)``.
    """
    all_names: list[str] = []
    for f in factors:
        for n in f.names:
            if n not in all_names:
                all_names.append(n)
    pool = string.ascii_letters
    assert len(all_names) < len(pool), "too many variables for a single einsum"
    var_letter = {n: pool[i] for i, n in enumerate(all_names)}
    batch = pool[len(all_names)]

    factor_subs = ["".join(var_letter[n] for n in f.names) for f in factors]
    contracted = [n for n in all_names if n != keep_name]
    prob_subs = [batch + var_letter[n] for n in contracted]
    out_sub = batch + (var_letter[keep_name] if keep_name is not None else "")
    eq = ",".join(factor_subs + prob_subs) + "->" + out_sub
    operands = [f.tensor.to(torch.float32) for f in factors]
    operands += [named_probs[n] for n in contracted]
    return torch.einsum(eq, *operands)
