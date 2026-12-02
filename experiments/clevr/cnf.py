"""CNF encoding of the CLEVR programs, for SDD (and any other knowledge compiler).

Every categorical variable is grounded into one Boolean indicator per value with an
**exactly-one** constraint; binary latents (``S_v_i``) use a single literal instead.

The ``attrs`` list is what makes the grounding comparison possible. With ``attrs=[96]``
each object is one 96-valued variable, so grounding costs 96 literals and
``1 + C(96,2) = 4561`` exactly-one clauses per object. With ``attrs=[3,8,2,2]`` the same
object costs ``3+8+2+2 = 15`` literals and ``4 + 3+28+1+1 = 37`` clauses — 123x fewer —
at the price of wider relation clauses (``2k`` literals instead of 2). APRICOT pays neither
cost, since a categorical variable is simply a mode.

``diff``, one clause per forbidden key tuple ``v`` per pair::

    not (K_i == K_j)  ->  ~x0_i^{v0} | ~x0_j^{v0} | ... | ~x{k-1}_i^{v_{k-1}} | ~x{k-1}_j^{v_{k-1}}

``countdiff``::

    S_v_i <=> S_v_{i-1} or (K_i == v)
        ->  ~x0_i^{v0} | .. | ~x{k-1}_i^{v_{k-1}} | s_v_i        (K_i == v  ->  S_v_i)
            ~s_v_{i-1} | s_v_i                                    (carry the state on)
            ~s_v_i | s_v_{i-1} | x{a}_i^{v_a}   for each a        (S_v_i -> prev or K_i == v)
    T_v = T_{v-1} + S_v_m
        ->  ~t_{v-1}^a | ~s_v_m^b | t_v^{a+b}                     for a, b
    Y = T_{D-1}
        ->  ~t_{D-1}^a | y^a

**Negative literals keep weight 1**, the same convention as ``experiments/mnistadd/cnf.py``
(and unlike ``experiments/mnistmul/cnf.py``): with the exactly-one constraints a model's
weight is then exactly ``prod_{i,a} p(X^a_i)``, so the circuit computes the same WMC as the
tensor program and the comparison is apples-to-apples.

Clause order matters a great deal. Domain (exactly-one) clauses are emitted **first** so
every relation clause is conjoined into an already-constrained circuit; conjoining them
last leaves the intermediates unconstrained and was measured ~600x slower.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from experiments.clevr.programs import (
    as_attrs,
    key_domain,
    key_values,
    s_varname,
    t_varname,
    var_order,
    x_varname,
    y_varname,
)


@dataclass
class VarSpec:
    """One variable, grounded into ``len(values)`` indicator literals at ``offset``."""

    name: str
    values: list[int]
    offset: int = 0
    kind: str = "latent"  # "attr" | "output" | "latent"

    @property
    def dim(self) -> int:
        return len(self.values)


@dataclass
class ClevrCNFSpec:
    m: int
    attrs: list[int]
    program: str
    layout: str = "object_major"
    order: list[str] = field(default_factory=list)
    specs: dict[str, VarSpec] = field(default_factory=dict)
    clauses: list[list[int]] = field(default_factory=list)
    nb_vars: int = 0

    @property
    def D(self) -> int:
        return key_domain(self.attrs)

    def lit(self, name: str, value: int) -> int:
        """Positive DIMACS literal asserting ``name == value``.

        Binary latents are stored as a single literal, so ``value=1`` is the literal and
        ``value=0`` its negation.
        """
        spec = self.specs[name]
        if spec.dim == 1:
            return (spec.offset + 1) if value else -(spec.offset + 1)
        return spec.offset + spec.values.index(value) + 1

    def var_slice(self, name: str) -> tuple[int, int]:
        spec = self.specs[name]
        return spec.offset, spec.offset + spec.dim

    def _add(self, name: str, values: list[int], kind: str) -> None:
        self.specs[name] = VarSpec(name, list(values), self.nb_vars, kind)
        self.order.append(name)
        self.nb_vars += len(values)

    def to_dimacs(self) -> str:
        lines = [f"p cnf {self.nb_vars} {len(self.clauses)}"]
        lines += [" ".join(map(str, cl)) + " 0" for cl in self.clauses]
        return "\n".join(lines) + "\n"


def _exactly_one(spec: VarSpec) -> list[list[int]]:
    lits = [spec.offset + t + 1 for t in range(spec.dim)]
    clauses = [list(lits)]
    for x in range(spec.dim):
        for y in range(x + 1, spec.dim):
            clauses.append([-lits[x], -lits[y]])
    return clauses


def build_cnf(
    m: int, attrs: list[int] | int, program: str, layout: str = "object_major"
) -> ClevrCNFSpec:
    """Build the CNF encoding of the requested program."""
    al = as_attrs(attrs)
    D = key_domain(al)
    cnf = ClevrCNFSpec(m=m, attrs=al, program=program, layout=layout)

    for name in var_order(m, al, "diff", layout):  # attribute variables, in layout order
        a = int(name[1:].split("_")[0])
        cnf._add(name, list(range(al[a])), "attr")
    if program == "countdiff":
        for v in range(D):
            for i in range(m):
                cnf._add(s_varname(v, i), [1], "latent")  # single literal, binary
        for v in range(D):
            cnf._add(t_varname(v), list(range(m + 1)), "latent")
        cnf._add(y_varname(), list(range(m + 1)), "output")

    # Domain constraints first — see the module docstring.
    for name in cnf.order:
        if cnf.specs[name].dim > 1:
            cnf.clauses.extend(_exactly_one(cnf.specs[name]))

    keys = key_values(al)

    if program == "diff":
        for i in range(m):
            for j in range(i + 1, m):
                for v in keys:
                    cnf.clauses.append(
                        [-cnf.lit(x_varname(a, i), v[a]) for a in range(len(al))]
                        + [-cnf.lit(x_varname(a, j), v[a]) for a in range(len(al))]
                    )
        return cnf

    if program != "countdiff":
        raise ValueError(f"unknown program {program!r}")

    for flat, v in enumerate(keys):
        for i in range(m):
            s_out = cnf.lit(s_varname(flat, i), 1)
            key_lits = [cnf.lit(x_varname(a, i), v[a]) for a in range(len(al))]
            # K_i == v  ->  S_v_i
            cnf.clauses.append([-x for x in key_lits] + [s_out])
            if i == 0:
                # S_v_0  ->  K_0 == v   (a conjunction, so one clause per attribute)
                for x in key_lits:
                    cnf.clauses.append([-s_out, x])
            else:
                s_in = cnf.lit(s_varname(flat, i - 1), 1)
                cnf.clauses.append([-s_in, s_out])
                for x in key_lits:
                    cnf.clauses.append([-s_out, s_in, x])

    for v in range(D):
        s = cnf.lit(s_varname(v, m - 1), 1)
        for b in (0, 1):
            s_lit = -s if b else s  # assert S_v_m == b
            if v == 0:
                cnf.clauses.append([s_lit, cnf.lit(t_varname(0), b)])
            else:
                for a in range(m + 1):
                    if a + b > m:
                        continue
                    cnf.clauses.append(
                        [-cnf.lit(t_varname(v - 1), a), s_lit,
                         cnf.lit(t_varname(v), a + b)]
                    )

    for a in range(m + 1):
        cnf.clauses.append([-cnf.lit(t_varname(D - 1), a), cnf.lit(y_varname(), a)])
    return cnf


def literal_order(cnf: ClevrCNFSpec) -> list[int]:
    """Vtree literal order following the variable order of the spec (i.e. the layout)."""
    lits: list[int] = []
    for name in cnf.order:
        lo, hi = cnf.var_slice(name)
        lits.extend(range(lo + 1, hi + 1))
    return lits


def exactly_one_share(cnf: ClevrCNFSpec) -> int:
    """How many of the clauses exist only to say "one value per variable"."""
    return sum(len(_exactly_one(cnf.specs[n])) for n in cnf.order
               if cnf.specs[n].dim > 1)


def build_log_lit_probs(
    cnf: ClevrCNFSpec, attr_probs: list[torch.Tensor], eps: float = 1e-12
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched log-weights for every literal; ``attr_probs[a]`` is ``(B, m, n_a)``.

    Negative literals keep weight 1 (see the module docstring), and every non-attribute
    variable is marginalized (weight 1 both ways).
    """
    B = attr_probs[0].shape[0]
    p_true = torch.ones(B, cnf.nb_vars, device=attr_probs[0].device,
                        dtype=attr_probs[0].dtype)
    p_false = torch.ones_like(p_true)
    for a in range(len(cnf.attrs)):
        for i in range(cnf.m):
            lo, hi = cnf.var_slice(x_varname(a, i))
            p_true[:, lo:hi] = attr_probs[a][:, i, :].clamp(min=eps, max=1.0)
    return p_true.log(), p_false.log()
