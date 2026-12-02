"""Factor program for the MNISTAdd task — one clause per output digit, no latents.

The task: two numbers ``A`` and ``B`` of ``N`` MNIST digits each are given as input.
An MNIST network predicts latent digit distributions for the ``2N`` input images, and
the rules of column addition derive a distribution over the ``(N+1)``-digit sum.

Variables
---------
* input digits ``A_i``/``B_i`` (coefficient of ``10^i``), ``i in {0, ..., N-1}``, domain 10;
* output digits ``Y_k`` (coefficient of ``10^k``), ``k in {0, ..., N}``, domain 10;
* carries ``C_i``, ``i in {0, ..., N-1}``, domain **2** — a column of two digits plus an
  incoming carry is at most ``9 + 9 + 1 = 19``, so the outgoing carry is 0 or 1.

Clauses (one per output digit, ``N + 1`` in total)::

    A_0 + B_0             = Y_0 + 10 C_0                 (no incoming carry)
    A_i + B_i + C_{i-1}   = Y_i + 10 C_i     i = 1..N-1
                  C_{N-1} = Y_N                          (top digit is the last carry)

Unlike MNISTMul there is nothing to factorize further: every clause already has a scope
of just ``{A_i, B_i, C_{i-1}, Y_i, C_i}``, i.e. a dense table of ``10*10*2*10*2 = 4000``
entries at *any* ``N``. So this experiment uses a **single** program (no latent variants).

Structure
---------
The clauses form a **chain**: clause ``i`` and clause ``i+1`` share exactly the carry
``C_i`` and nothing else. Laying the variables out as

    a0 b0 y0 c0 | a1 b1 y1 c1 | ... | a_{N-1} b_{N-1} y_{N-1} c_{N-1} | y_N

makes every clause's scope *contiguous* (clause ``i`` covers ``c_{i-1} .. c_i``), and the
TT of the full conjunction has bond dimension 2 across every block boundary — the cut only
has to carry the value of one carry bit. That is why :func:`fixed_var_order` can be handed
straight to APRICOT instead of running the ordering solver, and why the rounded
multiplication is essentially exact at any modest ``rmax``.

In the WMC framework each variable is fed a probability vector at evaluation time:
``a{i}``/``b{i}`` get the MNIST softmax, ``y{k}`` is either the queried variable or the
one-hot supervision, and ``c{i}`` gets an all-ones vector so the carry is marginalized.
"""

from __future__ import annotations

import string

import torch
from symtt.symbolic import SymTensor

from apricot.programs import CallableProgram

DIGIT_DOMAIN = 10  # domain of every A_i, B_i and Y_k variable
CARRY_DOMAIN = 2  # a column carry is 0 or 1


# ---------------------------------------------------------------------------
# Variable naming
# ---------------------------------------------------------------------------
def a_varname(i: int) -> str:
    """Name of input digit ``A_i`` (coefficient of ``10^i`` of the first number)."""
    return f"a{i}"


def b_varname(i: int) -> str:
    """Name of input digit ``B_i`` (coefficient of ``10^i`` of the second number)."""
    return f"b{i}"


def y_varname(k: int) -> str:
    """Name of output digit ``Y_k`` (coefficient of ``10^k`` of the sum)."""
    return f"y{k}"


def c_varname(i: int) -> str:
    """Name of carry variable ``C_i`` (out of column ``i``)."""
    return f"c{i}"


def num_output_digits(N: int) -> int:
    """The sum of two ``N``-digit numbers has at most ``N+1`` digits."""
    return N + 1


def input_varnames(N: int) -> list[str]:
    """Latent input-digit names ``a0..a_{N-1}, b0..b_{N-1}`` (the MNIST digits)."""
    return [a_varname(i) for i in range(N)] + [b_varname(i) for i in range(N)]


def output_varnames(N: int) -> list[str]:
    """Output-digit names ``y0..y_N``."""
    return [y_varname(k) for k in range(N + 1)]


def carry_varnames(N: int) -> list[str]:
    """Carry names ``c0..c_{N-1}``."""
    return [c_varname(i) for i in range(N)]


def all_varnames(N: int) -> list[str]:
    """Every variable name in the program (inputs, outputs, carries)."""
    return input_varnames(N) + output_varnames(N) + carry_varnames(N)


def var_domains(N: int) -> dict[str, int]:
    """Domain size of every variable."""
    d = {n: DIGIT_DOMAIN for n in input_varnames(N) + output_varnames(N)}
    d.update({n: CARRY_DOMAIN for n in carry_varnames(N)})
    return d


def latent_domains(N: int) -> dict[str, int]:
    """Non-input variables (outputs and carries) — fed all-ones in ``named_probs``."""
    dims = var_domains(N)
    return {n: dims[n] for n in output_varnames(N) + carry_varnames(N)}


def fixed_var_order(N: int) -> list[str]:
    """The chain order that makes every clause's scope contiguous.

    ``a0 b0 y0 c0 a1 b1 y1 c1 ... a_{N-1} b_{N-1} y_{N-1} c_{N-1} y_N``. Clause ``i``
    occupies ``c_{i-1} .. c_i`` and the top clause the final ``c_{N-1}, y_N`` — so no
    identity cores have to be inserted when broadcasting the factors to a common order
    (``apricot.ordering.cost_sigma`` of this order is 0), and every bond of the compiled
    conjunction only has to carry a carry bit. Handed to APRICOT in place of the solver.
    """
    order: list[str] = []
    for i in range(N):
        order += [a_varname(i), b_varname(i), y_varname(i), c_varname(i)]
    order.append(y_varname(N))
    return order


# ---------------------------------------------------------------------------
# Clause program
# ---------------------------------------------------------------------------
class AddClauseProgram(CallableProgram):
    """Program for the ``k``-th column-addition clause.

    Encodes ``A_k + B_k + C_{k-1} = Y_k + 10 C_k`` with the boundary conventions: no
    incoming carry at ``k = 0``, and at ``k = N`` there are no input digits and no
    outgoing carry, leaving ``C_{N-1} = Y_N``.
    """

    def __init__(self, k: int, N: int):
        self.k = k
        self.N = N
        self.has_digits = k <= N - 1
        self.c_in = c_varname(k - 1) if k >= 1 else None
        self.y = y_varname(k)
        self.c_out = c_varname(k) if k <= N - 1 else None

    def scope(self) -> list[str]:
        """Ordered variable names of this clause's scope (matches :func:`fixed_var_order`)."""
        names: list[str] = []
        if self.c_in is not None:
            names.append(self.c_in)
        if self.has_digits:
            names += [a_varname(self.k), b_varname(self.k)]
        names.append(self.y)
        if self.c_out is not None:
            names.append(self.c_out)
        return names

    def __call__(self, assignment: dict[str, int]) -> bool:
        lhs = assignment[self.c_in] if self.c_in is not None else 0
        if self.has_digits:
            lhs += assignment[a_varname(self.k)] + assignment[b_varname(self.k)]
        rhs = assignment[self.y] + 10 * (
            assignment[self.c_out] if self.c_out is not None else 0
        )
        return lhs == rhs


def _clause_truth_table(prog: AddClauseProgram) -> torch.Tensor:
    """Vectorized boolean truth table for a clause, in the order of ``prog.scope()``."""
    names = prog.scope()
    dims = [CARRY_DOMAIN if n.startswith("c") else DIGIT_DOMAIN for n in names]
    n = len(names)
    grids: dict[str, torch.Tensor] = {}
    for idx, name in enumerate(names):
        shape = [1] * n
        shape[idx] = dims[idx]
        grids[name] = torch.arange(dims[idx]).reshape(shape)

    lhs = grids[prog.c_in] if prog.c_in is not None else torch.zeros(1, dtype=torch.long)
    if prog.has_digits:
        lhs = lhs + grids[a_varname(prog.k)] + grids[b_varname(prog.k)]
    rhs = grids[prog.y] + 10 * (grids[prog.c_out] if prog.c_out is not None else 0)
    return (lhs == rhs).expand(dims).contiguous()


def get_factors(N: int) -> list[SymTensor]:
    """One boolean ``SymTensor`` factor per output-digit clause ``k = 0..N``."""
    factors: list[SymTensor] = []
    for k in range(N + 1):
        prog = AddClauseProgram(k, N)
        table = _clause_truth_table(prog)
        factors.append(
            SymTensor(table, prog.scope(), desc=f"add_clause_{k}")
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
    """Run column addition, returning ``(y, c)``.

    ``a_digits``/``b_digits`` are least-significant-first of length ``N``; ``y`` has
    length ``N+1`` (``Y_0..Y_N``) and ``c`` length ``N`` (``C_0..C_{N-1}``).
    """
    N = len(a_digits)
    assert len(b_digits) == N
    y = [0] * (N + 1)
    c = [0] * N
    carry = 0
    for k in range(N):
        total = a_digits[k] + b_digits[k] + carry
        y[k] = total % 10
        carry = total // 10
        c[k] = carry
    y[N] = carry
    return y, c


def assignment_from_digits(a_digits: list[int], b_digits: list[int]) -> dict[str, int]:
    """The unique consistent assignment (a, b, y, c) for the given input digits."""
    N = len(a_digits)
    y, c = reference_forward(a_digits, b_digits)
    asg: dict[str, int] = {}
    for i in range(N):
        asg[a_varname(i)] = a_digits[i]
        asg[b_varname(i)] = b_digits[i]
    for k in range(N + 1):
        asg[y_varname(k)] = y[k]
    for i in range(N):
        asg[c_varname(i)] = c[i]
    return asg


def count_violated(asg: dict[str, int], factors: list[SymTensor]) -> int:
    """Number of factors violated by a full assignment (0 iff it is consistent)."""
    return sum(0 if bool(f(**{n: asg[n] for n in f.names})) else 1 for f in factors)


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
    shape ``(batch,)`` (fully marginalized); with ``keep_name`` set, that variable's axis
    is kept unweighted, giving the per-factor marginal ``(batch, domain_keep)``.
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
    """Fuzzy per-factor renormalized marginals ``p(Y_k | inputs)``, shape ``(B, N+1, 10)``.

    Each output digit ``Y_k`` appears in exactly one clause; its marginal is that clause's
    WMC with the adjacent carries marginalized **locally**, renormalized over the 10
    classes. Severing the carry chain this way is the fuzzy bias: clause ``k`` no longer
    sees the carry value clause ``k-1`` actually produced (and clause ``N`` sees nothing
    but a uniform ``C_{N-1}``, so ``p(Y_N)`` carries no gradient at all). See ``README.md``.
    """
    y_factor: dict[str, SymTensor] = {}
    for f in factors:
        for name in f.names:
            if name.startswith("y"):
                y_factor[name] = f
    per_digit: list[torch.Tensor] = []
    for k in range(N + 1):
        f = y_factor[y_varname(k)]
        g = dense_factor_wmc(f, named_probs, keep_name=y_varname(k))  # (B, 10)
        per_digit.append(g / g.sum(dim=-1, keepdim=True).clamp(min=eps))
    return torch.stack(per_digit, dim=1)


def dense_program_log_wmc(
    factors: list[SymTensor], named_probs: dict[str, torch.Tensor], eps: float = 1e-12
) -> torch.Tensor:
    """Log of the *product* of per-factor WMCs (the fuzzy / product-t-norm WMC)."""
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
    ``sum_assignment prod_k factor_k * prod_v p_v`` — the quantity apricot compiles. Dense,
    so only usable for small ``N``; used as the reference in the tests.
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
