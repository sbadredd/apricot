r"""Factor programs for the CLEVR relational-constraint task.

A scene holds :math:`m` objects. Object :math:`i` carries one categorical variable per
attribute, :math:`X^a_i` with domain :math:`n_a`; its **key** is the tuple, with
:math:`D = \prod_a n_a` possible values. The constraint compares objects to each other and
never to a fixed description; see ``README.md`` for the symbol table and the
identifiability caveat.

The attribute list is the parametrization: ``attrs=[96]`` is a single joint-key variable,
``attrs=[3, 8, 2, 2]`` is the CLEVR-Hans attributes kept separate, and ``attrs=[3, 4]`` vs
``attrs=[2, 6]`` vs ``attrs=[12]`` are three factorizations of the *same* :math:`D = 12`.
Holding :math:`D` fixed while varying the factorization isolates attribute structure from
domain size.

``diff``
    .. math:: \Phi_\mathrm{alldiff} = \bigwedge_{1\le i<j\le m} \neg \bigwedge_a (X^a_i = X^a_j)

    :math:`\binom{m}{2}` clauses, each of scope :math:`\{X^a_i, X^a_j\}_a` and table
    :math:`D \times D` (however it is factorized). No auxiliary latents are needed —
    all-different *does* decompose into pairwise constraints. Output is one bit. Exact
    model count :math:`D(D-1)\cdots(D-m+1)`.

``countdiff``
    Output is the number of distinct kinds, :math:`Y = \lvert\{K_1,\dots,K_m\}\rvert`.
    Semantically two steps,

    .. math:: U_v = \bigvee_{i=1}^m [K_i = v], \qquad Y = \sum_{v=0}^{D-1} U_v

    Only the *sum* is genuinely forced to be recursive: its flat factor has
    :math:`2^D (m+1)` entries and the :math:`U_v` are already binary, so there is no way to
    shrink the scope. The OR is written in running form too, which needs no decoder
    variables and caps every scope at arity 3 (plus the attribute modes) — this is exactly
    the rank-2 TT of the same OR tensor.

    .. math::
        S_{v,1} &\Leftrightarrow [K_1 = v] \\
        S_{v,i} &\Leftrightarrow S_{v,i-1} \vee [K_i = v], \quad i = 2..m \\
        T_0 &= S_{0,m} \\
        T_v &= T_{v-1} + S_{v,m}, \quad v = 1..D-1 \\
        Y &= T_{D-1}

    :math:`Dm + D + 1` clauses. :math:`S_{v,i}` is the carry analogue: auxiliary, shared by
    two adjacent clauses of its chain, and marginalized. Exact model count :math:`D^m`.

Variable layout matters as much as the factorization; see :func:`var_order`.
"""

from __future__ import annotations

import itertools
import math
import string

import torch
from symtt.symbolic import SymTensor

from apricot.programs import CallableProgram

# CLEVR-Hans attribute domains (image_generation/data/properties.json).
CLEVR_HANS_ATTRS: list[int] = [3, 8, 2, 2]  # shape, colour, material, size -> D = 96


def as_attrs(attrs: list[int] | int) -> list[int]:
    """Accept either a list of attribute domains or a single joint-key domain."""
    return [attrs] if isinstance(attrs, int) else list(attrs)


def key_domain(attrs: list[int] | int) -> int:
    r""":math:`D = \prod_a n_a`."""
    return math.prod(as_attrs(attrs))


# ---------------------------------------------------------------------------
# Variable naming
# ---------------------------------------------------------------------------
def x_varname(a: int, i: int) -> str:
    """Attribute ``a`` of object ``i`` — the latent the perception network predicts."""
    return f"x{a}_{i}"


def object_varnames(i: int, attrs: list[int] | int) -> list[str]:
    """Every attribute variable of object ``i``."""
    return [x_varname(a, i) for a in range(len(as_attrs(attrs)))]


def s_varname(v: int, i: int) -> str:
    """``S_v_i`` — "some object among 1..i has key v". Binary, auxiliary."""
    return f"s{v}_{i}"


def t_varname(v: int) -> str:
    """``T_v`` — how many of the keys ``0..v`` occur in the scene."""
    return f"t{v}"


def y_varname() -> str:
    """The supervised output."""
    return "y"


def attr_varnames(m: int, attrs: list[int] | int) -> list[str]:
    return [x_varname(a, i) for i in range(m) for a in range(len(as_attrs(attrs)))]


def seen_varnames(m: int, D: int) -> list[str]:
    return [s_varname(v, i) for v in range(D) for i in range(m)]


def counter_varnames(D: int) -> list[str]:
    return [t_varname(v) for v in range(D)]


def var_domains(m: int, attrs: list[int] | int, program: str) -> dict[str, int]:
    """Domain size of every variable of the requested program."""
    al = as_attrs(attrs)
    dims = {x_varname(a, i): al[a] for i in range(m) for a in range(len(al))}
    if program == "countdiff":
        D = key_domain(al)
        dims.update({n: 2 for n in seen_varnames(m, D)})
        dims.update({n: m + 1 for n in counter_varnames(D)})
        dims[y_varname()] = m + 1
    return dims


def latent_domains(m: int, attrs: list[int] | int, program: str) -> dict[str, int]:
    """Non-attribute variables — fed all-ones so they are marginalized."""
    return {n: d for n, d in var_domains(m, attrs, program).items()
            if not n.startswith("x")}


def var_order(
    m: int, attrs: list[int] | int, program: str, layout: str = "object_major"
) -> list[str]:
    """Global variable order. ``layout`` decides where the attribute modes sit.

    ``object_major``
        ``x0_0 x1_0 .. | x0_1 x1_1 .. | ...`` — every object's attributes together. A cut
        between two objects must carry a whole key, so each pairwise factor has a rank-``D``
        bond.
    ``attribute_major``
        ``x0_0 x0_1 .. x0_{m-1} | x1_0 .. | ...`` — the same attribute of every object
        together (the "interleaved" layout). For a *single* pair this collapses the bond to
        2 at each attribute boundary: all that crosses is "have the attributes matched so
        far?". For the *conjunction* over many objects it instead has to carry the partition
        of the objects induced by the attributes seen so far, which overtakes
        ``C(D, m/2)`` around ``m = 4`` — measured in ``bench_layout.py``.

    Latents follow in both cases: each key's chain then its counter, then the output.
    """
    al = as_attrs(attrs)
    if layout == "object_major":
        order = attr_varnames(m, al)
    elif layout == "attribute_major":
        order = [x_varname(a, i) for a in range(len(al)) for i in range(m)]
    else:
        raise ValueError(f"unknown layout {layout!r}")
    if program == "countdiff":
        for v in range(key_domain(al)):
            order += [s_varname(v, i) for i in range(m)] + [t_varname(v)]
        order.append(y_varname())
    return order


def key_values(attrs: list[int] | int) -> list[tuple[int, ...]]:
    """The ``D`` key tuples, in the order the flat key index enumerates them."""
    return list(itertools.product(*[range(n) for n in as_attrs(attrs)]))


def eliminable_names(m: int, attrs: list[int] | int, program: str) -> list[str]:
    """Latents that may be summed out *during* the multiplication.

    Only names read out with uniform weight qualify: the auxiliary ``S`` and ``T`` chains
    — not the attribute variables (which carry the image evidence) and not the queried
    output ``Y``.

    This matters enormously for ``countdiff``. Each ``S_v_i`` sits in exactly two adjacent
    clauses of its chain, so it is *closed* as soon as they are multiplied and can be
    marginalized away immediately; left in, all ``D*m + D`` of them ride along as TT modes
    through every subsequent product, inflating both operands for the rest of the tree.
    That is the ``ve`` contraction of ``apricot/ve.py``, and the same reason MNISTAdd
    eliminates its carries and MNISTMul needs ``contraction=ve`` from ``N=3``.

    ``diff`` has no latents at all, so this is empty and the flag is a no-op.
    """
    if program == "diff":
        return []
    if program != "countdiff":
        raise ValueError(f"unknown program {program!r}")
    D = key_domain(attrs)
    return seen_varnames(m, D) + counter_varnames(D)


# ---------------------------------------------------------------------------
# Clause programs
# ---------------------------------------------------------------------------
class DistinctKeyProgram(CallableProgram):
    """``not (X_i == X_j)`` on every attribute at once."""

    def __init__(self, i: int, j: int, attrs: list[int]):
        self.i, self.j, self.attrs = i, j, list(attrs)

    def scope(self) -> list[str]:
        return object_varnames(self.i, self.attrs) + object_varnames(self.j, self.attrs)

    def __call__(self, asg: dict[str, int]) -> bool:
        return any(asg[x_varname(a, self.i)] != asg[x_varname(a, self.j)]
                   for a in range(len(self.attrs)))


class SeenProgram(CallableProgram):
    """``S_v_i <=> S_v_{i-1} or (K_i == v)``; at ``i = 0`` there is no incoming state."""

    def __init__(self, v: tuple[int, ...], i: int, attrs: list[int]):
        self.v, self.i, self.attrs = tuple(v), i, list(attrs)
        flat = 0
        for n, c in zip(attrs, self.v):
            flat = flat * n + c
        self.flat = flat
        self.s_in = s_varname(flat, i - 1) if i >= 1 else None
        self.s_out = s_varname(flat, i)

    def scope(self) -> list[str]:
        names = [self.s_in] if self.s_in is not None else []
        return names + object_varnames(self.i, self.attrs) + [self.s_out]

    def __call__(self, asg: dict[str, int]) -> bool:
        prev = asg[self.s_in] if self.s_in is not None else 0
        here = all(asg[x_varname(a, self.i)] == self.v[a] for a in range(len(self.attrs)))
        return bool(asg[self.s_out]) == (bool(prev) or here)


class CounterProgram(CallableProgram):
    """``T_v = T_{v-1} + S_v_m``; at ``v = 0`` there is no incoming count."""

    def __init__(self, v: int, m: int):
        self.v, self.m = v, m
        self.t_in = t_varname(v - 1) if v >= 1 else None
        self.s = s_varname(v, m - 1)
        self.t_out = t_varname(v)

    def scope(self) -> list[str]:
        names = [self.t_in] if self.t_in is not None else []
        return names + [self.s, self.t_out]

    def __call__(self, asg: dict[str, int]) -> bool:
        prev = asg[self.t_in] if self.t_in is not None else 0
        return asg[self.t_out] == prev + asg[self.s]


class OutputProgram(CallableProgram):
    """``Y = T_{D-1}`` — the top clause, mirroring MNISTAdd's ``C_{N-1} = Y_N``."""

    def __init__(self, D: int):
        self.t = t_varname(D - 1)

    def scope(self) -> list[str]:
        return [self.t, y_varname()]

    def __call__(self, asg: dict[str, int]) -> bool:
        return asg[y_varname()] == asg[self.t]


# ---------------------------------------------------------------------------
# Factor construction
# ---------------------------------------------------------------------------
def _table(prog: CallableProgram, dims: list[int]) -> torch.Tensor:
    """Boolean truth table of a clause, in the order of ``prog.scope()``."""
    names = prog.scope()
    grids = torch.meshgrid(*[torch.arange(d) for d in dims], indexing="ij")
    flat = [g.reshape(-1) for g in grids]
    out = torch.zeros(len(flat[0]), dtype=torch.bool)
    for n in range(len(flat[0])):
        out[n] = prog({name: int(flat[a][n]) for a, name in enumerate(names)})
    return out.reshape(dims)


def diff_factors(m: int, attrs: list[int] | int) -> list[SymTensor]:
    r""":math:`\binom{m}{2}` clauses "objects ``i`` and ``j`` differ somewhere"."""
    al = as_attrs(attrs)
    D = key_domain(al)
    # D x D off-diagonal, reshaped onto the attribute modes of the two objects
    table = (torch.ones(D, D) - torch.eye(D)).bool().reshape(*al, *al)
    factors: list[SymTensor] = []
    for i in range(m):
        for j in range(i + 1, m):
            prog = DistinctKeyProgram(i, j, al)
            factors.append(
                SymTensor(table, prog.scope(), desc=f"distinct_{i}_{j}")
            )
    return factors


def countdiff_factors(m: int, attrs: list[int] | int) -> list[SymTensor]:
    """The ``D*m + D + 1`` clauses of the ``countdiff`` program."""
    al = as_attrs(attrs)
    D = key_domain(al)
    factors: list[SymTensor] = []
    for v in key_values(al):
        for i in range(m):
            prog = SeenProgram(v, i, al)
            dims = ([2] if i >= 1 else []) + al + [2]
            factors.append(
                SymTensor(_table(prog, dims), prog.scope(),
                          desc=f"seen_{prog.flat}_{i}")
            )
    for v in range(D):
        prog = CounterProgram(v, m)
        dims = [m + 1, 2, m + 1] if v >= 1 else [2, m + 1]
        factors.append(
            SymTensor(_table(prog, dims), prog.scope(), desc=f"count_{v}")
        )
    prog = OutputProgram(D)
    factors.append(
        SymTensor(_table(prog, [m + 1, m + 1]), prog.scope(), desc="output")
    )
    return factors


def get_factors(m: int, attrs: list[int] | int, program: str) -> list[SymTensor]:
    if program == "diff":
        return diff_factors(m, attrs)
    if program == "countdiff":
        return countdiff_factors(m, attrs)
    raise ValueError(f"unknown program {program!r}")


# ---------------------------------------------------------------------------
# Exact references (unweighted) — these depend only on D, not on its factorization
# ---------------------------------------------------------------------------
def log_falling(D: int, m: int) -> float:
    r""":math:`\log D(D-1)\cdots(D-m+1)` — the all-different key assignments."""
    if m > D:
        return -math.inf
    return sum(math.log(D - k) for k in range(m))


def log_mc_exact(m: int, attrs: list[int] | int, program: str) -> float:
    """Exact log model count of the compiled conjunction."""
    D = key_domain(attrs)
    if program == "diff":
        return log_falling(D, m)
    if program == "countdiff":
        return m * math.log(D)
    raise ValueError(f"unknown program {program!r}")


def count_models_exact(m: int, attrs: list[int] | int) -> list[int]:
    r""":math:`\#\{K : Y = t\} = D(D-1)\cdots(D-t+1)\,S(m,t)`, for ``t = 0..m``."""
    D = key_domain(attrs)
    stirling = [[0] * (m + 1) for _ in range(m + 1)]
    stirling[0][0] = 1
    for n in range(1, m + 1):
        for t in range(1, n + 1):
            stirling[n][t] = t * stirling[n - 1][t] + stirling[n - 1][t - 1]
    out = []
    for t in range(m + 1):
        falling = 1
        for k in range(t):
            falling *= D - k
        out.append(falling * stirling[m][t] if t <= D else 0)
    return out


# ---------------------------------------------------------------------------
# Exact references (weighted)
# ---------------------------------------------------------------------------
def permanent_dp(P: torch.Tensor) -> float:
    r"""WMC of all-different: the rectangular permanent, by subset DP over objects.

    ``P`` is ``(m, D)`` with ``P[i]`` object ``i``'s key distribution. Processes key values
    one at a time, ``dp_v[S] = dp_{v-1}[S] + sum_{i in S} dp_{v-1}[S \ {i}] * P[i, v]``,
    in ``O(D * 2^m * m)`` — comfortable to ``m ~ 16``.
    """
    m, D = P.shape
    dp = torch.zeros(1 << m, dtype=torch.float64)
    dp[0] = 1.0
    subsets = torch.arange(1 << m)
    for v in range(D):
        new = dp.clone()
        col = P[:, v].to(torch.float64)
        for i in range(m):
            bit = 1 << i
            src = subsets[(subsets & bit) == 0]
            new[src | bit] += dp[src] * col[i]
        dp = new
    return float(dp[(1 << m) - 1])


def count_dist_dp(P: torch.Tensor) -> torch.Tensor:
    """Distribution over ``Y`` = number of distinct keys, shape ``(m+1,)``, ``O(D 3^m m)``."""
    m, D = P.shape
    dp = torch.zeros(1 << m, m + 1, dtype=torch.float64)
    dp[0, 0] = 1.0
    for v in range(D):
        col = P[:, v].to(torch.float64)
        new = dp.clone()
        for S in range(1 << m):
            free = [i for i in range(m) if not (S >> i) & 1]
            for mask in range(1, 1 << len(free)):
                w, T = 1.0, 0
                for b, i in enumerate(free):
                    if (mask >> b) & 1:
                        w *= float(col[i])
                        T |= 1 << i
                if w:
                    new[S | T, 1:] += dp[S, :-1] * w
        dp = new
    return dp[(1 << m) - 1]


# ---------------------------------------------------------------------------
# Dense WMC (reference semantics shared by the apricot/fuzzy paths)
# ---------------------------------------------------------------------------
_BATCH = "Z"  # reserved for the batch axis
_LETTERS = string.ascii_letters.replace(_BATCH, "")


def dense_factor_wmc(
    factor: SymTensor, named_probs: dict[str, torch.Tensor], keep_name: str | None = None
) -> torch.Tensor:
    """WMC of a single factor by einsum over its scope (``(B,)`` or ``(B, dom_keep)``)."""
    names = list(factor.names)
    sub = _LETTERS[: len(names)]
    if keep_name is None:
        contracted, out = names, _BATCH
    else:
        idx = names.index(keep_name)
        contracted = [n for i, n in enumerate(names) if i != idx]
        out = _BATCH + sub[idx]
    prob_sub = ",".join(_BATCH + sub[names.index(n)] for n in contracted)
    eq = sub + ("," + prob_sub if prob_sub else "") + "->" + out
    ops = [factor.tensor.to(torch.float64)] + [
        named_probs[n].to(torch.float64) for n in contracted
    ]
    return torch.einsum(eq, *ops)


def fuzzy_log_wmc(
    factors: list[SymTensor], named_probs: dict[str, torch.Tensor], eps: float = 1e-300
) -> torch.Tensor:
    """Log of the *product* of per-clause WMCs — what the fuzzy baseline counts."""
    total = None
    for f in factors:
        w = dense_factor_wmc(f, named_probs).clamp(min=eps).log()
        total = w if total is None else total + w
    return total


def dense_joint_wmc(
    factors: list[SymTensor],
    named_probs: dict[str, torch.Tensor],
    keep_name: str | None = None,
) -> torch.Tensor:
    """Exact joint WMC in a single einsum. Dense — only usable for small ``m``, ``D``."""
    names: list[str] = []
    for f in factors:
        for n in f.names:
            if n not in names:
                names.append(n)
    assert len(names) <= len(_LETTERS), "too many variables for a single einsum"
    letter = {n: _LETTERS[i] for i, n in enumerate(names)}
    contracted = [n for n in names if n != keep_name]
    eq = ",".join("".join(letter[n] for n in f.names) for f in factors)
    eq += "".join("," + _BATCH + letter[n] for n in contracted)
    eq += "->" + _BATCH + (letter[keep_name] if keep_name is not None else "")
    ops = [f.tensor.to(torch.float64) for f in factors]
    ops += [named_probs[n].to(torch.float64) for n in contracted]
    return torch.einsum(eq, *ops)


# ---------------------------------------------------------------------------
# Feeding the network's predictions in
# ---------------------------------------------------------------------------
def joint_key_probs(attr_probs: list[torch.Tensor]) -> torch.Tensor:
    r"""``(B, m, D)`` joint key distribution from per-attribute softmaxes.

    :math:`p(K_i = v) = \prod_a p^a_i(v_a)` — the outer product of the heads, which assumes
    the attribute predictions are independent within an object. Used only by the exact
    references; APRICOT never materializes it, since each attribute is its own mode.
    """
    out = attr_probs[0]
    for p in attr_probs[1:]:
        out = out.unsqueeze(-1) * p.unsqueeze(-2)
        out = out.reshape(out.shape[0], out.shape[1], -1)
    return out


def build_named_probs(
    attr_probs: list[torch.Tensor], m: int, attrs: list[int] | int, program: str
) -> dict[str, torch.Tensor]:
    """``attr_probs[a]`` is ``(B, m, n_a)``; latents get all-ones so they marginalize."""
    al = as_attrs(attrs)
    named = {x_varname(a, i): attr_probs[a][:, i, :]
             for i in range(m) for a in range(len(al))}
    B = attr_probs[0].shape[0]
    dtype, device = attr_probs[0].dtype, attr_probs[0].device
    for name, dim in latent_domains(m, al, program).items():
        named[name] = torch.ones(B, dim, dtype=dtype, device=device)
    return named


def ones_attr_probs(m: int, attrs: list[int] | int) -> list[torch.Tensor]:
    """All-ones weights, for unweighted model counting."""
    return [torch.ones(1, m, n, dtype=torch.float64) for n in as_attrs(attrs)]


# ---------------------------------------------------------------------------
# Latent-free ("flat") encodings — the fuzzy baseline that keeps no chain
# ---------------------------------------------------------------------------
MAX_FLAT_ELEMS: int = 6e8  # ~2.4 GiB in float32; beyond this we report OOM rather than die


class AllDifferentFlatProgram(CallableProgram):
    r"""One clause over every key and the output: :math:`Y \Leftrightarrow \bigwedge_{i<j} K_i \neq K_j`."""

    def __init__(self, m: int, attrs: list[int]):
        self.m, self.attrs = m, list(attrs)

    def scope(self) -> list[str]:
        return attr_varnames(self.m, self.attrs) + [y_varname()]

    def __call__(self, assignment: dict[str, int]) -> int:
        keys = [
            tuple(assignment[x_varname(a, i)] for a in range(len(self.attrs)))
            for i in range(self.m)
        ]
        return int((len(set(keys)) == self.m) == bool(assignment[y_varname()]))


class DistinctCountFlatProgram(CallableProgram):
    r"""One clause over every key and the output: :math:`Y = |\{K_1,\dots,K_m\}|`."""

    def __init__(self, m: int, attrs: list[int]):
        self.m, self.attrs = m, list(attrs)

    def scope(self) -> list[str]:
        return attr_varnames(self.m, self.attrs) + [y_varname()]

    def __call__(self, assignment: dict[str, int]) -> int:
        keys = [
            tuple(assignment[x_varname(a, i)] for a in range(len(self.attrs)))
            for i in range(self.m)
        ]
        return int(len(set(keys)) == assignment[y_varname()])


def flat_factors(m: int, attrs: list[int] | int, program: str) -> list[SymTensor]:
    r"""The program written **without latents**: clauses over the concepts and $Y$ only.

    This is the encoding ``README.md`` calls "obvious but broken". Dropping the $S_{v,i}$ /
    $T_v$ chain leaves nothing to route information through, so the relation between the
    keys and $Y$ has to be stated in one piece: a table of $D^m (m{+}1)$ entries for
    ``countdiff`` and $2 D^m$ for ``diff``. It is exact where it fits and impossible where
    it does not — $D^m$ grows past any memory budget in a couple of objects, which is the
    same wall MNISTMul's inline encoding hits.

    Raises ``MemoryError`` (rather than taking the process down) once the table would
    exceed ``MAX_FLAT_ELEMS``.
    """
    al = as_attrs(attrs)
    D = key_domain(al)
    n_y = 2 if program == "diff" else m + 1
    elems = (D ** m) * n_y
    if elems > MAX_FLAT_ELEMS:
        raise MemoryError(
            f"latent-free {program} at m={m}, D={D} needs a {D}^{m} x {n_y} table "
            f"= {elems:.3g} entries (~{elems * 4 / 2**30:.1f} GiB in float32)"
        )
    prog = (AllDifferentFlatProgram(m, al) if program == "diff"
            else DistinctCountFlatProgram(m, al))
    # Built by broadcasting, not by enumerating assignments: `_table` would need D^m
    # Python calls (96^4 = 85M at pairwise m=4). `views[i]` is a reshaped arange, so the
    # comparisons below broadcast to (D,)*m without ever materialising an index grid.
    idx = torch.arange(D)
    views = [idx.reshape([-1 if k == i else 1 for k in range(m)]) for i in range(m)]
    fresh = []
    for i in range(m):
        new_i = torch.ones([D] * m, dtype=torch.bool)
        for j in range(i):
            new_i &= views[i] != views[j]
        fresh.append(new_i)
    n_distinct = torch.stack(fresh).sum(0)  # (D,)*m, number of distinct keys
    if program == "diff":
        table = torch.stack([n_distinct != m, n_distinct == m], dim=-1)
    else:
        table = torch.stack([n_distinct == t for t in range(n_y)], dim=-1)
    table = table.reshape(*([*al] * m), n_y)
    return [SymTensor(table, prog.scope(), desc=f"flat_{program}")]


def exact_count_dist(P: torch.Tensor) -> torch.Tensor:
    """Distribution over ``Y`` = number of distinct keys, ``(m+1,)`` — any ``m``.

    Inclusion-exclusion over subsets of the ``D`` KEY VALUES rather than the ``m``
    objects: with ``G_b = sum_{|B|=b} prod_i P(K_i in B)``,
    ``P(Y=t) = sum_{b<=t} (-1)^{t-b} C(D-b, t-b) G_b``. Cost ``O(2^D (D + m))`` —
    exponential in ``D`` (fine at 12) and *independent of m*, so it provides the exact
    weighted-count reference at the ``m`` where ``count_dist_dp`` (``O(D 3^m m)``) and
    every compiler are out of reach. Validated against ``count_dist_dp`` to 1e-15
    (m=3,5), against the exact-SDD WMC bench at m=2,4 to the reported digit, and it
    reproduces the published d4-referenced fuzzy WMC at m=8 (1.38e40 vs 1.4e40).

    Reporting convention: WMC errors derived from this are quoted in log10, not nats.
    """
    m, D = P.shape
    P = P.double()
    masks = torch.tensor([[(B >> v) & 1 for v in range(D)] for B in range(1 << D)],
                         dtype=torch.float64)
    g = (P @ masks.T).prod(0)                       # P(all objects inside B), per B
    G = torch.zeros(D + 1, dtype=torch.float64)
    G.index_add_(0, masks.sum(1).long(), g)
    out = torch.zeros(m + 1, dtype=torch.float64)
    for t in range(1, min(m, D) + 1):
        out[t] = sum((-1) ** (t - b) * math.comb(D - b, t - b) * float(G[b])
                     for b in range(t + 1))
    return out
