"""Validation of the CNF encoding of the MNISTMul ``latent`` program.

The checks, in order of how much they pin down:

1. Structural: literal map round-trips, exactly-one is present for every variable.
2. Soundness: the true assignment for every input pair satisfies every clause.
3. Completeness/uniqueness: the model count is exactly ``10 ** (2N)`` — i.e. every
   input pair has exactly one satisfying extension and there are no spurious models.
   Verified with an independent SDD model count (pysdd).
4. Semantics: the WMC marginals over each output digit match the exact
   variable-elimination marginals of the tensor program.
"""

from __future__ import annotations

import itertools

import pytest
import torch

from experiments.mnistmul.cnf import (
    build_latent_cnf,
    build_log_lit_probs,
    full_assignment,
    solved_literal_order,
    violated_clauses,
)
from experiments.mnistmul.programs import (
    a_varname,
    b_varname,
    reference_forward,
    y_varname,
)


def _sample_inputs(N: int, limit: int, seed: int = 0) -> list[tuple[int, ...]]:
    combos = list(itertools.product(range(10), repeat=2 * N))
    if len(combos) <= limit:
        return combos
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(combos), generator=g)[:limit].tolist()
    return [combos[i] for i in idx]


# ---------------------------------------------------------------------------
# 1. Structure
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N", [1, 2])
def test_literal_map_roundtrips(N):
    cnf = build_latent_cnf(N)
    seen = {}
    for name in cnf.order:
        spec = cnf.specs[name]
        for value in spec.values:
            lit = cnf.lit(name, value)
            assert 1 <= lit <= cnf.nb_vars
            assert lit not in seen, f"literal {lit} reused by {name}={value} and {seen[lit]}"
            seen[lit] = (name, value)
    # every literal id is claimed by exactly one (variable, value) pair
    assert len(seen) == cnf.nb_vars


@pytest.mark.parametrize("N", [1, 2])
def test_exactly_one_present(N):
    cnf = build_latent_cnf(N)
    clause_set = {frozenset(cl) for cl in cnf.clauses}
    for name in cnf.order:
        spec = cnf.specs[name]
        lits = [cnf.lit(name, v) for v in spec.values]
        assert frozenset(lits) in clause_set, f"missing at-least-one for {name}"
        for x in range(len(lits)):
            for y in range(x + 1, len(lits)):
                assert frozenset({-lits[x], -lits[y]}) in clause_set, (
                    f"missing at-most-one for {name} ({spec.values[x]},{spec.values[y]})"
                )


@pytest.mark.parametrize("N", [1, 2])
def test_input_literals_are_contiguous_and_first(N):
    """build_log_lit_probs relies on the input block layout."""
    cnf = build_latent_cnf(N)
    expected = [a_varname(i) for i in range(N)] + [b_varname(j) for j in range(N)]
    assert cnf.input_names() == expected
    for pos, name in enumerate(expected):
        lo, hi = cnf.var_slice(name)
        assert (lo, hi) == (10 * pos, 10 * (pos + 1))


# ---------------------------------------------------------------------------
# 2. Soundness
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N", [1, 2])
def test_true_assignments_satisfy_all_clauses(N):
    cnf = build_latent_cnf(N)
    for combo in _sample_inputs(N, limit=400):
        a, b = list(combo[:N]), list(combo[N:])
        asg = full_assignment(cnf, a, b)
        bad = violated_clauses(cnf, asg)
        assert not bad, f"A={a} B={b} violates {len(bad)} clauses, e.g. {bad[:3]}"


@pytest.mark.parametrize("N", [1, 2])
def test_assignment_values_are_in_pruned_domains(N):
    """Domain pruning must not exclude any reachable value."""
    cnf = build_latent_cnf(N)
    for combo in _sample_inputs(N, limit=400):
        a, b = list(combo[:N]), list(combo[N:])
        asg = full_assignment(cnf, a, b)
        for name, value in asg.items():
            assert value in cnf.specs[name].values, f"{name}={value} outside pruned domain"


@pytest.mark.parametrize("N", [1, 2])
def test_output_digits_match_reference_product(N):
    cnf = build_latent_cnf(N)
    for combo in _sample_inputs(N, limit=200):
        a, b = list(combo[:N]), list(combo[N:])
        asg = full_assignment(cnf, a, b)
        digits = [asg[y_varname(k)] for k in range(2 * N)]
        value = sum(d * 10**k for k, d in enumerate(digits))
        a_val = sum(d * 10**i for i, d in enumerate(a))
        b_val = sum(d * 10**j for j, d in enumerate(b))
        assert value == a_val * b_val


# ---------------------------------------------------------------------------
# 3. Completeness / uniqueness (independent model count via SDD)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N", [1, 2])
def test_model_count_is_10_pow_2N(N):
    """Each input pair must extend to exactly one model, and nothing else may satisfy."""
    pytest.importorskip("pysdd")
    from pysdd.sdd import SddManager, Vtree

    cnf = build_latent_cnf(N)
    # The locality-aware order is essential: a declaration-order vtree does not
    # finish at N=2 (see solved_literal_order).
    vtree = Vtree(
        var_count=cnf.nb_vars,
        var_order=solved_literal_order(cnf),
        vtree_type="balanced",
    )
    mgr = SddManager.from_vtree(vtree)
    mgr.auto_gc_and_minimize_off()
    node = mgr.true()
    for clause in cnf.clauses:
        lits = [mgr.literal(lit) for lit in clause]
        disj = lits[0]
        for lit in lits[1:]:
            disj = disj | lit
        node = node & disj
    assert node.model_count() == 10 ** (2 * N)


# ---------------------------------------------------------------------------
# 4. Semantics: WMC marginals match the tensor program's exact marginals
# ---------------------------------------------------------------------------
def _ve_marginals(N, a, b):
    """Exact per-digit marginals of the latent tensor program, by variable elimination."""
    from experiments.mnistmul.programs_latent import (
        get_factors,
        latent_domains,
        var_domains,
    )

    factors = get_factors(N)
    doms = var_domains(N)
    lat = latent_domains(N)
    weights = {}
    for i in range(N):
        weights[a_varname(i)] = torch.nn.functional.one_hot(torch.tensor(a[i]), 10).double()
        weights[b_varname(i)] = torch.nn.functional.one_hot(torch.tensor(b[i]), 10).double()
    for name, d in lat.items():
        weights[name] = torch.ones(d, dtype=torch.double)

    out = []
    for k in range(2 * N):
        keep = y_varname(k)
        F = [(list(f.names), f.tensor.double()) for f in factors]
        F += [([v], w) for v, w in weights.items() if v != keep]
        elim = [v for v in doms if v != keep]
        while elim:
            best = min(elim, key=lambda v: sum(1 for nm, _ in F if v in nm))
            inv = [(nm, t) for nm, t in F if best in nm]
            rest_f = [(nm, t) for nm, t in F if best not in nm]
            names = []
            for nm, _ in inv:
                for n in nm:
                    if n not in names:
                        names.append(n)
            sub = {n: chr(97 + i) for i, n in enumerate(names)}
            keep_names = [n for n in names if n != best]
            expr = ",".join("".join(sub[n] for n in nm) for nm, _ in inv)
            expr += "->" + "".join(sub[n] for n in keep_names)
            F = rest_f + [(keep_names, torch.einsum(expr, *[t for _, t in inv]))]
            elim.remove(best)
        res = torch.ones(10, dtype=torch.double)
        for _, t in F:
            res = res * t
        out.append(res / res.sum())
    return torch.stack(out)


def _cnf_marginals(cnf, N, a, b):
    """Per-digit marginals obtained by brute-force WMC over the CNF's models.

    Enumerates the (unique) model per input pair, which is tractable because the
    encoding is functional: sum over all input pairs, weighting by the input probs.
    """
    probs = torch.zeros(1, 2 * N, 10)
    for i in range(N):
        probs[0, i, a[i]] = 1.0
        probs[0, N + i, b[i]] = 1.0
    log_pt, log_pf = build_log_lit_probs(cnf, probs, y_onehot=None, eps=1e-12)

    acc = torch.zeros(2 * N, 10, dtype=torch.double)
    for combo in itertools.product(range(10), repeat=2 * N):
        aa, bb = list(combo[:N]), list(combo[N:])
        asg = full_assignment(cnf, aa, bb)
        # weight of this model = product over positive literals of p_true
        # (all other literals are false; latents have weight 1 either way)
        w = 0.0
        for i in range(N):
            w += log_pt[0, cnf.lit(a_varname(i), aa[i]) - 1].item()
            w += log_pt[0, cnf.lit(b_varname(i), bb[i]) - 1].item()
        weight = torch.tensor(w, dtype=torch.double).exp()
        for k in range(2 * N):
            acc[k, asg[y_varname(k)]] += weight
    return acc / acc.sum(-1, keepdim=True)


@pytest.mark.parametrize("N", [1, 2])
def test_wmc_marginals_match_tensor_program(N):
    cnf = build_latent_cnf(N)
    for combo in _sample_inputs(N, limit=5, seed=3):
        a, b = list(combo[:N]), list(combo[N:])
        got = _cnf_marginals(cnf, N, a, b)
        want = _ve_marginals(N, a, b)
        assert torch.allclose(got, want, atol=1e-9), (
            f"A={a} B={b}\n got={got.argmax(-1).tolist()}\nwant={want.argmax(-1).tolist()}"
        )


@pytest.mark.parametrize("N", [1, 2])
def test_marginals_are_onehot_at_true_digits(N):
    """With confident inputs the exact marginal must be one-hot at the true product."""
    cnf = build_latent_cnf(N)
    for combo in _sample_inputs(N, limit=5, seed=7):
        a, b = list(combo[:N]), list(combo[N:])
        got = _cnf_marginals(cnf, N, a, b)
        truth, _ = reference_forward(a, b)
        assert got.argmax(-1).tolist() == truth
        assert torch.allclose(got.max(-1).values, torch.ones(2 * N, dtype=torch.double))


# ---------------------------------------------------------------------------
# 5. Weight construction
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N", [1, 2])
def test_latents_are_marginalized_with_unit_weight(N):
    cnf = build_latent_cnf(N)
    probs = torch.rand(3, 2 * N, 10).softmax(-1)
    log_pt, log_pf = build_log_lit_probs(cnf, probs)
    for name in cnf.latent_names():
        lo, hi = cnf.var_slice(name)
        assert torch.allclose(log_pt[:, lo:hi], torch.zeros(3, hi - lo))
        assert torch.allclose(log_pf[:, lo:hi], torch.zeros(3, hi - lo))


@pytest.mark.parametrize("N", [1, 2])
def test_input_weights_follow_the_network_softmax(N):
    cnf = build_latent_cnf(N)
    probs = torch.rand(2, 2 * N, 10).softmax(-1)
    log_pt, _ = build_log_lit_probs(cnf, probs, eps=1e-12)
    for i in range(N):
        lo, hi = cnf.var_slice(a_varname(i))
        assert torch.allclose(log_pt[:, lo:hi].exp(), probs[:, i, :], atol=1e-6)
        lo, hi = cnf.var_slice(b_varname(i))
        assert torch.allclose(log_pt[:, lo:hi].exp(), probs[:, N + i, :], atol=1e-6)
