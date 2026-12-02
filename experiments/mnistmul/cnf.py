"""CNF encoding of the MNISTMul programs (``latent`` and ``carry``), for SDD/d4.

Motivation
----------
``programs_latent`` expresses long multiplication with only **binary** relations:
every constraint has two "input" variables that functionally determine its outputs.
That is exactly what makes a compact CNF possible — each relation becomes a family of
ternary clauses instead of a table exponential in the number of input digits.

Encoding
--------
Every categorical variable ``V`` with domain ``dom(V)`` is grounded into ``|dom(V)|``
Boolean indicator literals, with an **exactly-one** constraint (at-least-one clause +
pairwise at-most-one clauses). The relations are then::

    P_ij = A_i * B_j          ->  ~a_i^x  | ~b_j^y  | p_ij^{x*y}
    s_{k,L} = s_{k,L-1} + P   ->  ~s^u    | ~p^v    | s'^{u+v}
    S_k + C_{k-1} = Y_k + 10 C_k
                              ->  ~S^s | ~c^t | y_k^{(s+t) % 10}
                                  ~S^s | ~c^t | c_k^{(s+t) // 10}
    C_{2N-2} = Y_{2N-1}       ->  ~c^v | y_{2N-1}^v

Because every non-input variable is functionally determined by the inputs and carries
an exactly-one constraint, each assignment of the ``2N`` input digits extends to
**exactly one** model. Hence ``#models == 10 ** (2N)``, which is the primary
validation check (see ``tests/test_mnistmul_cnf.py``).

Domain pruning
--------------
``P_ij`` ranges over products of two digits: only 37 of the 82 values in ``[0, 81]``
are attainable. Since at-most-one is quadratic in the domain size, we ground each
latent over its set of *reachable* values only. This does not change the distribution
over ``Y`` (unreachable values have no support), it just shrinks the CNF a lot.

Weights at inference time
-------------------------
``build_log_lit_probs`` follows ``experiments/mnistadd/cnf.py``:

* input digits ``a_i``/``b_j``  -> the MNIST network softmax on the positive literals,
* output digits ``y_k``        -> one-hot evidence (conditional WMC) or weight 1
                                  (marginalized, to *read off* the marginal),
* every latent (``p``/``s``/``c``) -> weight 1 for both polarities, i.e. summed out,
* **negative literals always get weight 1**.

With the exactly-one constraints a model then weighs exactly
``prod_v p_v(value_v)`` — the same WMC the tensor programs compute, and the
convention under which ``d log WMC / d log p(lit)`` is the posterior of that literal.
(Weighting negative literals ``1 - p`` instead multiplies every model by a
value-dependent factor ``prod_{j != value} (1 - p(j))``, which computes a different
quantity and breaks the marginal identity.) Weights need not be normalized for WMC;
giving a latent ``p_true = p_false = 1`` marginalizes it, and the exactly-one
constraint makes its contribution exactly 1.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import torch

from experiments.mnistmul.domains import product_values
from experiments.mnistmul.programs import (
    DIGIT_DOMAIN,
    a_varname,
    b_varname,
    c_varname,
    carry_domains,
    partial_sum_pairs,
    reference_forward,
    y_varname,
)


def pp_varname(i: int, j: int) -> str:
    """Name of the partial-product latent ``P_ij = A_i * B_j``."""
    return f"p{i}_{j}"


def sum_varname(k: int, level: int) -> str:
    """Name of the running-sum latent for position ``k`` after ``level`` terms."""
    return f"s{k}_{level}"


# ---------------------------------------------------------------------------
# Variable specification
# ---------------------------------------------------------------------------
@dataclass
class VarSpec:
    """One categorical variable, grounded into ``len(values)`` indicator literals.

    ``values[t]`` is the integer value encoded by the ``t``-th literal, and the
    DIMACS literal id of that indicator is ``offset + t + 1`` (1-indexed).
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
class MulCNFSpec:
    """The full variable layout plus the clause list of the encoding."""

    N: int
    order: list[str] = field(default_factory=list)
    specs: dict[str, VarSpec] = field(default_factory=dict)
    clauses: list[list[int]] = field(default_factory=list)
    nb_vars: int = 0

    # -- literal helpers ---------------------------------------------------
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

    # -- DIMACS ------------------------------------------------------------
    def to_dimacs(self) -> str:
        lines = [f"p cnf {self.nb_vars} {len(self.clauses)}"]
        lines += [" ".join(map(str, cl)) + " 0" for cl in self.clauses]
        return "\n".join(lines) + "\n"

    def write_dimacs(self, path: str) -> None:
        with open(path, "w") as f:
            f.write(self.to_dimacs())


# ---------------------------------------------------------------------------
# Reachable-value domains
# ---------------------------------------------------------------------------
def _product_values() -> list[int]:
    """Attainable values of ``A_i * B_j`` (37 of 82) — shared with the tensor programs."""
    return list(product_values())


def _sum_values(left: list[int], right: list[int]) -> list[int]:
    """Attainable values of ``left + right``."""
    return sorted({u + v for u in left for v in right})


def position_sum_varname(k: int, N: int) -> str:
    """Name of the variable holding the positional sum ``S_k``.

    With a single term the partial product *is* the positional sum, so no running-sum
    variable is introduced.
    """
    terms = partial_sum_pairs(k, N)
    if len(terms) == 1:
        return pp_varname(*terms[0])
    return sum_varname(k, len(terms))


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------
def _exactly_one(spec: VarSpec) -> list[list[int]]:
    """At-least-one + pairwise at-most-one clauses for one categorical variable."""
    lits = [spec.offset + t + 1 for t in range(spec.dim)]
    clauses = [list(lits)]
    for x in range(spec.dim):
        for y in range(x + 1, spec.dim):
            clauses.append([-lits[x], -lits[y]])
    return clauses


def build_latent_cnf(N: int) -> MulCNFSpec:
    """Build the CNF encoding of the ``latent`` program for ``N``-digit inputs."""
    cnf = MulCNFSpec(N=N)
    carry_dims = carry_domains(N)
    prod_vals = _product_values()

    # ---- variable layout -------------------------------------------------
    # Inputs first so their literal block is contiguous and easy to fill from the
    # network softmax, then outputs, then the latents.
    for i in range(N):
        cnf._add(a_varname(i), list(range(DIGIT_DOMAIN)), "input")
    for j in range(N):
        cnf._add(b_varname(j), list(range(DIGIT_DOMAIN)), "input")
    for k in range(2 * N):
        cnf._add(y_varname(k), list(range(DIGIT_DOMAIN)), "output")
    for k in range(2 * N - 1):
        cnf._add(c_varname(k), list(range(carry_dims[k])), "latent")
    for i in range(N):
        for j in range(N):
            cnf._add(pp_varname(i, j), prod_vals, "latent")
    # running sums, with reachable domains chained level by level
    sum_domain: dict[str, list[int]] = {}
    for k in range(2 * N - 1):
        terms = partial_sum_pairs(k, N)
        if len(terms) < 2:
            continue
        acc = prod_vals
        for level in range(2, len(terms) + 1):
            acc = _sum_values(acc, prod_vals)
            name = sum_varname(k, level)
            cnf._add(name, acc, "latent")
            sum_domain[name] = acc

    # ---- exactly-one per variable ---------------------------------------
    for name in cnf.order:
        cnf.clauses.extend(_exactly_one(cnf.specs[name]))

    # ---- P_ij = A_i * B_j ------------------------------------------------
    for i in range(N):
        for j in range(N):
            pv = pp_varname(i, j)
            for x in range(DIGIT_DOMAIN):
                for y in range(DIGIT_DOMAIN):
                    cnf.clauses.append(
                        [-cnf.lit(a_varname(i), x), -cnf.lit(b_varname(j), y),
                         cnf.lit(pv, x * y)]
                    )

    # ---- running sums ----------------------------------------------------
    for k in range(2 * N - 1):
        terms = partial_sum_pairs(k, N)
        if len(terms) < 2:
            continue
        left = pp_varname(*terms[0])
        for level in range(2, len(terms) + 1):
            right = pp_varname(*terms[level - 1])
            out = sum_varname(k, level)
            for u in cnf.specs[left].values:
                for v in cnf.specs[right].values:
                    cnf.clauses.append(
                        [-cnf.lit(left, u), -cnf.lit(right, v), cnf.lit(out, u + v)]
                    )
            left = out

    # ---- carry clauses ---------------------------------------------------
    for k in range(2 * N - 1):
        s_name = position_sum_varname(k, N)
        y_name = y_varname(k)
        c_out = c_varname(k)
        if k == 0:
            for s in cnf.specs[s_name].values:
                cnf.clauses.append([-cnf.lit(s_name, s), cnf.lit(y_name, s % 10)])
                cnf.clauses.append([-cnf.lit(s_name, s), cnf.lit(c_out, s // 10)])
        else:
            c_in = c_varname(k - 1)
            for s in cnf.specs[s_name].values:
                for t in cnf.specs[c_in].values:
                    tot = s + t
                    base = [-cnf.lit(s_name, s), -cnf.lit(c_in, t)]
                    cnf.clauses.append(base + [cnf.lit(y_name, tot % 10)])
                    cnf.clauses.append(base + [cnf.lit(c_out, tot // 10)])
    # top clause: the final carry is the most significant digit
    top_c = c_varname(2 * N - 2)
    top_y = y_varname(2 * N - 1)
    for v in cnf.specs[top_c].values:
        assert v < DIGIT_DOMAIN, f"top carry value {v} does not fit in a digit"
        cnf.clauses.append([-cnf.lit(top_c, v), cnf.lit(top_y, v)])

    return cnf


# ---------------------------------------------------------------------------
# Reference assignment (for validation)
# ---------------------------------------------------------------------------
def build_carry_cnf(N: int) -> MulCNFSpec:
    """CNF encoding of the ``carry`` program (no ``P_ij``/``S_k`` latents).

    Here ``z_k = sum_{i+j=k} A_i B_j`` is inlined, so position ``k``'s relation ranges
    over all ``2 m_k`` input digits at once::

        ~a_{i1}^{x1} | ~b_{j1}^{y1} | ... | ~c_{k-1}^t | y_k^{(z+t) % 10}
        ~a_{i1}^{x1} | ~b_{j1}^{y1} | ... | ~c_{k-1}^t | c_k^{(z+t) // 10}

    That is ``2 * 10^(2 m_k) * |C_{k-1}|`` clauses for position ``k`` — the exact dual
    of the tensor case: the carry program has *fewer variables* but its clause count is
    exponential in the number of terms, whereas ``latent`` keeps every
    relation binary at the cost of extra latent variables.
    """
    cnf = MulCNFSpec(N=N)
    carry_dims = carry_domains(N)

    for i in range(N):
        cnf._add(a_varname(i), list(range(DIGIT_DOMAIN)), "input")
    for j in range(N):
        cnf._add(b_varname(j), list(range(DIGIT_DOMAIN)), "input")
    for k in range(2 * N):
        cnf._add(y_varname(k), list(range(DIGIT_DOMAIN)), "output")
    for k in range(2 * N - 1):
        cnf._add(c_varname(k), list(range(carry_dims[k])), "latent")

    for name in cnf.order:
        cnf.clauses.extend(_exactly_one(cnf.specs[name]))

    for k in range(2 * N - 1):
        terms = partial_sum_pairs(k, N)
        y_name = y_varname(k)
        c_out = c_varname(k)
        c_in_vals = cnf.specs[c_varname(k - 1)].values if k else [0]
        # every joint assignment of this position's input digits
        for combo in itertools.product(range(DIGIT_DOMAIN), repeat=2 * len(terms)):
            xs = combo[: len(terms)]
            ys = combo[len(terms) :]
            z = sum(xs[t] * ys[t] for t in range(len(terms)))
            neg = [-cnf.lit(a_varname(i), xs[t]) for t, (i, _) in enumerate(terms)]
            neg += [-cnf.lit(b_varname(j), ys[t]) for t, (_, j) in enumerate(terms)]
            for t_val in c_in_vals:
                base = list(neg)
                if k:
                    base.append(-cnf.lit(c_varname(k - 1), t_val))
                tot = z + t_val
                cnf.clauses.append(base + [cnf.lit(y_name, tot % 10)])
                cnf.clauses.append(base + [cnf.lit(c_out, tot // 10)])

    top_c = c_varname(2 * N - 2)
    top_y = y_varname(2 * N - 1)
    for v in cnf.specs[top_c].values:
        assert v < DIGIT_DOMAIN, f"top carry value {v} does not fit in a digit"
        cnf.clauses.append([-cnf.lit(top_c, v), cnf.lit(top_y, v)])

    return cnf


PROGRAMS = ("carry", "latent")


def build_cnf(N: int, program: str = "latent") -> MulCNFSpec:
    """Build the CNF for the named program (see ``PROGRAMS``)."""
    if program == "carry":
        return build_carry_cnf(N)
    if program == "latent":
        return build_latent_cnf(N)
    raise ValueError(f"program must be one of {PROGRAMS}, got {program!r}")


def scopes_for(N: int, program: str) -> list[list[str]]:
    """Relation scopes of the named program (drives the vtree variable order)."""
    if program == "carry":
        return carry_relation_scopes(N)
    return latent_relation_scopes(N)


def solved_literal_order_for(cnf: MulCNFSpec, program: str) -> list[int]:
    """Vtree variable order keeping each relation's variables adjacent."""
    from apricot.ordering import solve as solve_ordering

    scopes = scopes_for(cnf.N, program)
    names = sorted(set(v for sc in scopes for v in sc))
    order = solve_ordering(names, scopes, use_spectral=True, use_greedy=False, use_local=False)
    order = [v for v in order if v in cnf.specs]
    assert set(order) == set(cnf.order), "solved order must cover every variable"
    lits: list[int] = []
    for name in order:
        lo, hi = cnf.var_slice(name)
        lits.extend(range(lo + 1, hi + 1))
    return lits


def carry_relation_scopes(N: int) -> list[list[str]]:
    """Categorical-variable scopes of the carry program's relations."""
    scopes: list[list[str]] = []
    for k in range(2 * N - 1):
        terms = partial_sum_pairs(k, N)
        scope = [a_varname(i) for (i, _) in terms] + [b_varname(j) for (_, j) in terms]
        if k:
            scope.append(c_varname(k - 1))
        scope += [y_varname(k), c_varname(k)]
        scopes.append(scope)
    scopes.append([c_varname(2 * N - 2), y_varname(2 * N - 1)])
    return scopes


def latent_relation_scopes(N: int) -> list[list[str]]:
    """Categorical-variable scope of every ``latent``-program relation (the constraint
    hypergraph). Used to solve a locality-aware variable order for the SDD vtree.
    """
    scopes: list[list[str]] = []
    for i in range(N):
        for j in range(N):
            scopes.append([a_varname(i), b_varname(j), pp_varname(i, j)])
    for k in range(2 * N - 1):
        terms = partial_sum_pairs(k, N)
        if len(terms) < 2:
            continue
        left = pp_varname(*terms[0])
        for level in range(2, len(terms) + 1):
            out = sum_varname(k, level)
            scopes.append([left, pp_varname(*terms[level - 1]), out])
            left = out
    for k in range(2 * N - 1):
        s = position_sum_varname(k, N)
        scope = [s] + ([c_varname(k - 1)] if k else []) + [y_varname(k), c_varname(k)]
        scopes.append(scope)
    scopes.append([c_varname(2 * N - 2), y_varname(2 * N - 1)])
    return scopes


def solved_literal_order(cnf: MulCNFSpec) -> list[int]:
    """A vtree variable order that keeps each relation's variables adjacent.

    A naive (declaration-order) vtree scatters related variables and makes the SDD
    blow up — at ``N=2`` it had not finished after 22 minutes, whereas this order
    compiles in ~20s. Same principle as the TT ``var_order``: locality decides the
    size of the compiled representation.
    """
    from apricot.ordering import solve as solve_ordering

    is_carry = not any(n.startswith("p") for n in cnf.order)
    scopes = carry_relation_scopes(cnf.N) if is_carry else latent_relation_scopes(cnf.N)
    names = sorted(set(v for s in scopes for v in s))
    order = solve_ordering(names, scopes, use_spectral=True, use_greedy=False, use_local=False)
    order = [v for v in order if v in cnf.specs]
    assert set(order) == set(cnf.order), "solved order must cover every variable"
    lits: list[int] = []
    for name in order:
        lo, hi = cnf.var_slice(name)
        lits.extend(range(lo + 1, hi + 1))
    return lits


def full_assignment(cnf: MulCNFSpec, a_digits: list[int], b_digits: list[int]) -> dict[str, int]:
    """The unique consistent value assignment for the given input digits."""
    N = cnf.N
    asg: dict[str, int] = {}
    for i in range(N):
        asg[a_varname(i)] = a_digits[i]
        asg[b_varname(i)] = b_digits[i]
    for i in range(N):
        for j in range(N):
            asg[pp_varname(i, j)] = a_digits[i] * b_digits[j]
    for k in range(2 * N - 1):
        terms = partial_sum_pairs(k, N)
        if len(terms) < 2:
            continue
        acc = asg[pp_varname(*terms[0])]
        for level in range(2, len(terms) + 1):
            acc += asg[pp_varname(*terms[level - 1])]
            asg[sum_varname(k, level)] = acc
    y, c = reference_forward(a_digits, b_digits)
    for k in range(2 * N):
        asg[y_varname(k)] = y[k]
    for k in range(2 * N - 1):
        asg[c_varname(k)] = c[k]
    return asg


def assignment_to_model(cnf: MulCNFSpec, asg: dict[str, int]) -> set[int]:
    """Set of positive literals of the model corresponding to a value assignment."""
    return {cnf.lit(name, asg[name]) for name in cnf.order}


def clause_satisfied(clause: list[int], positives: set[int]) -> bool:
    return any((lit > 0 and lit in positives) or (lit < 0 and -lit not in positives)
               for lit in clause)


def violated_clauses(cnf: MulCNFSpec, asg: dict[str, int]) -> list[list[int]]:
    """Clauses not satisfied by the model induced by ``asg`` (empty iff consistent)."""
    pos = assignment_to_model(cnf, asg)
    return [cl for cl in cnf.clauses if not clause_satisfied(cl, pos)]


# ---------------------------------------------------------------------------
# Weights for WMC (mirrors main_sddaco.build_log_lit_probs)
# ---------------------------------------------------------------------------
def build_log_lit_probs(
    cnf: MulCNFSpec,
    probs: torch.Tensor,
    y_onehot: torch.Tensor | None = None,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched log-weights for every CNF literal.

    Args:
        cnf: the encoding (defines the literal layout).
        probs: ``(B, 2N, 10)`` network softmax over the input digits, ordered
            ``a_0..a_{N-1}, b_0..b_{N-1}`` (matching ``build_named_probs``).
        y_onehot: optional ``(B, 2N, 10)`` one-hot evidence for the output digits.
            If ``None`` the outputs are marginalized (weight 1), which is what you
            want when reading a marginal off the WMC.
        eps: clamp for the probabilities, to keep logs finite.

    Returns:
        ``(log_p_true, log_p_false)``, each ``(B, nb_vars)``. Latents get weight 1
        for both polarities so they are summed out. **Negative literals always get
        weight 1** (log 0): with the exactly-one constraints a model then weighs
        exactly ``prod_v p_v(value_v)`` — the same WMC as the tensor programs (see
        the module docstring, and the CNF weighting note in
        ``experiments/mnistadd/README.md``).
    """
    N, B = cnf.N, probs.shape[0]
    device = probs.device
    p_true = torch.ones(B, cnf.nb_vars, device=device)
    p_false = torch.ones(B, cnf.nb_vars, device=device)

    def _set(name: str, vec: torch.Tensor) -> None:
        lo, hi = cnf.var_slice(name)
        p_true[:, lo:hi] = vec.clamp(min=eps, max=1.0 - eps)

    for i in range(N):
        _set(a_varname(i), probs[:, i, :])
        _set(b_varname(i), probs[:, N + i, :])
    if y_onehot is not None:
        for k in range(2 * N):
            _set(y_varname(k), y_onehot[:, k, :].to(probs.dtype))
    return p_true.log(), p_false.log()
