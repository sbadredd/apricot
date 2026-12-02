"""CNF encoding of the MNISTAdd program, for SDD (and any other knowledge compiler).

Encoding
--------
Every categorical variable ``V`` is grounded into ``|dom(V)|`` Boolean indicator literals
with an **exactly-one** constraint (at-least-one clause + pairwise at-most-one clauses).
The clauses of ``experiments/mnistadd/programs.py`` are then::

    A_0 + B_0 = Y_0 + 10 C_0   ->  ~a_0^x | ~b_0^y | y_0^{(x+y) % 10}
                                   ~a_0^x | ~b_0^y | c_0^{(x+y) // 10}
    A_i + B_i + C_{i-1} = ...  ->  ~a_i^x | ~b_i^y | ~c_{i-1}^t | y_i^{(x+y+t) % 10}
                                   ~a_i^x | ~b_i^y | ~c_{i-1}^t | c_i^{(x+y+t) // 10}
    C_{N-1} = Y_N              ->  ~c_{N-1}^t | y_N^t

Because every non-input variable is functionally determined by the inputs and carries an
exactly-one constraint, each assignment of the ``2N`` input digits extends to **exactly
one** model. Hence ``#models == 10 ** (2N)`` — the primary validation check (see
``tests/test_mnistadd_cnf.py``).

Size: ``2N`` digit vars (46 clauses each of exactly-one) + ``N+1`` output digits + ``N``
binary carries, and ``2 * 100 * 2`` relation clauses per column. Everything is linear in
``N``, so even ``N=15`` is a ~7k-clause CNF.

Variable order
--------------
:func:`literal_order` follows the program's chain order (``a_i b_i y_i c_i`` per column),
which keeps each relation's literals adjacent in the vtree. As in MNISTMul, the vtree
order is what decides whether the SDD stays small — but here we do not need the ordering
solver, the chain is the answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from experiments.mnistadd.programs import (
    CARRY_DOMAIN,
    DIGIT_DOMAIN,
    a_varname,
    b_varname,
    c_varname,
    fixed_var_order,
    reference_forward,
    y_varname,
)


@dataclass
class VarSpec:
    """One categorical variable, grounded into ``len(values)`` indicator literals.

    ``values[t]`` is the integer value encoded by the ``t``-th literal, whose DIMACS id
    is ``offset + t + 1`` (1-indexed).
    """

    name: str
    values: list[int]
    offset: int = 0
    kind: str = "latent"  # "input" | "output" | "latent"

    @property
    def dim(self) -> int:
        return len(self.values)

    def index_of(self, value: int) -> int:
        return self.values.index(value)


@dataclass
class AddCNFSpec:
    """The full variable layout plus the clause list of the encoding."""

    N: int
    order: list[str] = field(default_factory=list)
    specs: dict[str, VarSpec] = field(default_factory=dict)
    clauses: list[list[int]] = field(default_factory=list)
    nb_vars: int = 0

    def lit(self, name: str, value: int) -> int:
        """Positive DIMACS literal asserting ``name == value``."""
        spec = self.specs[name]
        return spec.offset + spec.index_of(value) + 1

    def var_slice(self, name: str) -> tuple[int, int]:
        """``(start, end)`` 0-indexed half-open range of this variable's literals."""
        spec = self.specs[name]
        return spec.offset, spec.offset + spec.dim

    def input_names(self) -> list[str]:
        return [n for n in self.order if self.specs[n].kind == "input"]

    def output_names(self) -> list[str]:
        return [n for n in self.order if self.specs[n].kind == "output"]

    def latent_names(self) -> list[str]:
        return [n for n in self.order if self.specs[n].kind == "latent"]

    def _add(self, name: str, values: list[int], kind: str) -> None:
        spec = VarSpec(name=name, values=list(values), offset=self.nb_vars, kind=kind)
        self.specs[name] = spec
        self.order.append(name)
        self.nb_vars += spec.dim

    def to_dimacs(self) -> str:
        lines = [f"p cnf {self.nb_vars} {len(self.clauses)}"]
        lines += [" ".join(map(str, cl)) + " 0" for cl in self.clauses]
        return "\n".join(lines) + "\n"

    def write_dimacs(self, path: str) -> None:
        with open(path, "w") as f:
            f.write(self.to_dimacs())


def _exactly_one(spec: VarSpec) -> list[list[int]]:
    """At-least-one + pairwise at-most-one clauses for one categorical variable."""
    lits = [spec.offset + t + 1 for t in range(spec.dim)]
    clauses = [list(lits)]
    for x in range(spec.dim):
        for y in range(x + 1, spec.dim):
            clauses.append([-lits[x], -lits[y]])
    return clauses


def build_cnf(N: int) -> AddCNFSpec:
    """Build the CNF encoding of the MNISTAdd program for ``N``-digit inputs."""
    cnf = AddCNFSpec(N=N)

    # Inputs first so their literal block is contiguous and easy to fill from the network
    # softmax, then the outputs, then the carries.
    for i in range(N):
        cnf._add(a_varname(i), list(range(DIGIT_DOMAIN)), "input")
    for i in range(N):
        cnf._add(b_varname(i), list(range(DIGIT_DOMAIN)), "input")
    for k in range(N + 1):
        cnf._add(y_varname(k), list(range(DIGIT_DOMAIN)), "output")
    for i in range(N):
        cnf._add(c_varname(i), list(range(CARRY_DOMAIN)), "latent")

    for name in cnf.order:
        cnf.clauses.extend(_exactly_one(cnf.specs[name]))

    for k in range(N):
        c_in_vals = cnf.specs[c_varname(k - 1)].values if k else [0]
        for x in range(DIGIT_DOMAIN):
            for y in range(DIGIT_DOMAIN):
                for t in c_in_vals:
                    base = [-cnf.lit(a_varname(k), x), -cnf.lit(b_varname(k), y)]
                    if k:
                        base.append(-cnf.lit(c_varname(k - 1), t))
                    tot = x + y + t
                    cnf.clauses.append(base + [cnf.lit(y_varname(k), tot % 10)])
                    cnf.clauses.append(base + [cnf.lit(c_varname(k), tot // 10)])

    # top clause: the most significant digit is the last carry
    for t in cnf.specs[c_varname(N - 1)].values:
        cnf.clauses.append([-cnf.lit(c_varname(N - 1), t), cnf.lit(y_varname(N), t)])

    return cnf


def literal_order(cnf: AddCNFSpec) -> list[int]:
    """Vtree literal order following the program's chain order (see :func:`fixed_var_order`)."""
    order = fixed_var_order(cnf.N)
    assert set(order) == set(cnf.order), "chain order must cover every CNF variable"
    lits: list[int] = []
    for name in order:
        lo, hi = cnf.var_slice(name)
        lits.extend(range(lo + 1, hi + 1))
    return lits


# ---------------------------------------------------------------------------
# Reference assignment (for validation)
# ---------------------------------------------------------------------------
def full_assignment(cnf: AddCNFSpec, a_digits: list[int], b_digits: list[int]) -> dict[str, int]:
    """The unique consistent value assignment for the given input digits."""
    N = cnf.N
    asg: dict[str, int] = {}
    for i in range(N):
        asg[a_varname(i)] = a_digits[i]
        asg[b_varname(i)] = b_digits[i]
    y, c = reference_forward(a_digits, b_digits)
    for k in range(N + 1):
        asg[y_varname(k)] = y[k]
    for i in range(N):
        asg[c_varname(i)] = c[i]
    return asg


def assignment_to_model(cnf: AddCNFSpec, asg: dict[str, int]) -> set[int]:
    """Set of positive literals of the model corresponding to a value assignment."""
    return {cnf.lit(name, asg[name]) for name in cnf.order}


def clause_satisfied(clause: list[int], positives: set[int]) -> bool:
    return any((lit > 0 and lit in positives) or (lit < 0 and -lit not in positives)
               for lit in clause)


def violated_clauses(cnf: AddCNFSpec, asg: dict[str, int]) -> list[list[int]]:
    """Clauses not satisfied by the model induced by ``asg`` (empty iff consistent)."""
    pos = assignment_to_model(cnf, asg)
    return [cl for cl in cnf.clauses if not clause_satisfied(cl, pos)]


# ---------------------------------------------------------------------------
# Weights for WMC
# ---------------------------------------------------------------------------
def build_log_lit_probs(
    cnf: AddCNFSpec,
    probs: torch.Tensor,
    y_onehot: torch.Tensor | None = None,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched log-weights for every CNF literal.

    Args:
        cnf: the encoding (defines the literal layout).
        probs: ``(B, 2N, 10)`` network softmax over the input digits, ordered
            ``a_0..a_{N-1}, b_0..b_{N-1}`` (matching ``build_named_probs``).
        y_onehot: optional ``(B, N+1, 10)`` one-hot evidence for the output digits. If
            ``None`` the outputs are marginalized (weight 1), which is what you want when
            reading a marginal off the WMC.
        eps: clamp for the probabilities, to keep logs finite.

    Returns ``(log_p_true, log_p_false)``, each ``(B, nb_vars)``.

    **Negative literals always keep weight 1.** Every categorical variable carries an
    exactly-one constraint, so a model picks exactly one indicator per variable and its
    weight is then exactly ``prod_v p_v(value_v)`` — i.e. the circuit computes *the same*
    WMC as the tensor program (``programs.dense_joint_wmc``), which is what makes the
    apricot/SDD comparison apples-to-apples. Weighting the negative literals by ``1 - p`` (as
    ``experiments/mnistmul/cnf.py`` does) would multiply each model by an extra
    value-dependent ``prod_{u != value} (1 - p_u)`` and distort the objective — and it
    would also break the ``d log WMC / d log p(lit) == p(lit)`` identity that
    ``main_sddaco`` reads the marginals off.
    """
    N, B = cnf.N, probs.shape[0]
    device = probs.device
    p_true = torch.ones(B, cnf.nb_vars, device=device)
    p_false = torch.ones(B, cnf.nb_vars, device=device)

    def _set(name: str, vec: torch.Tensor) -> None:
        lo, hi = cnf.var_slice(name)
        p_true[:, lo:hi] = vec.clamp(min=eps, max=1.0)

    for i in range(N):
        _set(a_varname(i), probs[:, i, :])
        _set(b_varname(i), probs[:, N + i, :])
    if y_onehot is not None:
        for k in range(N + 1):
            _set(y_varname(k), y_onehot[:, k, :].to(probs.dtype))
    return p_true.log(), p_false.log()
