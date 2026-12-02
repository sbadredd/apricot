"""Validation of the CNF encoding of the MNISTAdd program.

1. Structural: the literal map round-trips and exactly-one is present for every variable.
2. Soundness: the true assignment for every input pair satisfies every clause.
3. Completeness/uniqueness: the model count is exactly ``10 ** (2N)`` — every input pair
   has exactly one satisfying extension and there are no spurious models. Verified with an
   independent SDD model count (pysdd).
4. Semantics: the WMC marginals over each output digit match the exact joint marginals of
   the tensor program.
"""

from __future__ import annotations

import itertools

import pytest
import torch

from experiments.mnistadd.cnf import (
    build_cnf,
    build_log_lit_probs,
    full_assignment,
    literal_order,
    violated_clauses,
)
from experiments.mnistadd.programs import (
    a_varname,
    b_varname,
    c_varname,
    dense_joint_wmc,
    get_factors,
    latent_domains,
    reference_forward,
    y_varname,
)

pysdd = pytest.importorskip("pysdd")


def _sample_inputs(N: int, limit: int, seed: int = 0) -> list[tuple[int, ...]]:
    combos = list(itertools.product(range(10), repeat=2 * N))
    if len(combos) <= limit:
        return combos
    g = torch.Generator().manual_seed(seed)
    return [combos[i] for i in torch.randperm(len(combos), generator=g)[:limit].tolist()]


def _compile(spec):
    """Fold every clause into a single SDD over the chain-ordered vtree."""
    from pysdd.sdd import SddManager, Vtree

    vtree = Vtree(var_count=spec.nb_vars, var_order=literal_order(spec),
                  vtree_type="balanced")
    mgr = SddManager.from_vtree(vtree)
    mgr.auto_gc_and_minimize_off()
    node = mgr.true()
    for clause in spec.clauses:
        lits = [mgr.literal(x) for x in clause]
        disj = lits[0]
        for lit in lits[1:]:
            disj = disj | lit
        node = node & disj
    return mgr, node


# ---------------------------------------------------------------------------
# 1. Structure
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N", [1, 2, 15])
def test_layout(N):
    spec = build_cnf(N)
    assert spec.nb_vars == 2 * N * 10 + (N + 1) * 10 + N * 2
    assert spec.input_names() == [a_varname(i) for i in range(N)] + [
        b_varname(i) for i in range(N)
    ]
    assert spec.output_names() == [y_varname(k) for k in range(N + 1)]
    assert spec.latent_names() == [c_varname(i) for i in range(N)]
    for name in spec.order:
        lo, hi = spec.var_slice(name)
        for t, value in enumerate(spec.specs[name].values):
            assert spec.lit(name, value) == lo + t + 1
        assert hi - lo == spec.specs[name].dim
    order = literal_order(spec)
    assert sorted(order) == list(range(1, spec.nb_vars + 1))


# ---------------------------------------------------------------------------
# 2. Soundness
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N", [1, 2, 4])
def test_true_assignment_satisfies_the_cnf(N):
    spec = build_cnf(N)
    for combo in _sample_inputs(N, 300):
        asg = full_assignment(spec, list(combo[:N]), list(combo[N:]))
        assert violated_clauses(spec, asg) == []


@pytest.mark.parametrize("N", [1, 2])
def test_wrong_output_digit_violates_the_cnf(N):
    spec = build_cnf(N)
    asg = full_assignment(spec, [7] * N, [8] * N)
    for k in range(N + 1):
        bad = dict(asg)
        bad[y_varname(k)] = (bad[y_varname(k)] + 1) % 10
        assert violated_clauses(spec, bad)


# ---------------------------------------------------------------------------
# 3. Model count
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N", [1, 2, 3])
def test_model_count_is_10_pow_2N(N):
    spec = build_cnf(N)
    mgr, node = _compile(spec)
    mgr.auto_gc_and_minimize_off()
    assert node.global_model_count() == 10 ** (2 * N)


# ---------------------------------------------------------------------------
# 4. Semantics — WMC marginals match the tensor program's exact joint marginals
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N", [1, 2])
def test_wmc_marginals_match_the_tensor_program(N):
    spec = build_cnf(N)
    mgr, node = _compile(spec)
    wmc_manager = node.wmc(log_mode=True)
    factors = get_factors(N)

    torch.manual_seed(0)
    for _ in range(5):
        probs = torch.rand(1, 2 * N, 10)
        probs = probs / probs.sum(-1, keepdim=True)
        log_t, log_f = build_log_lit_probs(spec, probs)

        for lit in range(1, spec.nb_vars + 1):
            wmc_manager.set_literal_weight(lit, float(log_t[0, lit - 1]))
            wmc_manager.set_literal_weight(-lit, float(log_f[0, lit - 1]))

        named = {}
        for i in range(N):
            named[a_varname(i)] = probs[:, i, :]
            named[b_varname(i)] = probs[:, N + i, :]
        for name, dim in latent_domains(N).items():
            named[name] = torch.ones(1, dim)

        for k in range(N + 1):
            # circuit marginal of y_k: sum of the WMC restricted to each indicator
            lo, hi = spec.var_slice(y_varname(k))
            circuit = []
            for t in range(lo, hi):
                for u in range(lo, hi):  # pin y_k to value t
                    wmc_manager.set_literal_weight(u + 1, 0.0 if u == t else -1e30)
                circuit.append(wmc_manager.propagate())
            for u in range(lo, hi):  # restore
                wmc_manager.set_literal_weight(u + 1, float(log_t[0, u]))
            circuit_t = torch.tensor(circuit).exp()
            circuit_t = circuit_t / circuit_t.sum()

            tensor_t = dense_joint_wmc(factors, named, keep_name=y_varname(k))[0]
            tensor_t = tensor_t / tensor_t.sum()
            assert torch.allclose(circuit_t, tensor_t, atol=1e-4), (
                f"N={N} k={k}\ncircuit={circuit_t}\ntensor ={tensor_t}"
            )


@pytest.mark.parametrize("N", [1, 2])
def test_conditional_wmc_is_the_probability_of_the_true_sum(N):
    """With one-hot evidence on the y_k the WMC is exactly p(correct sum | inputs)."""
    spec = build_cnf(N)
    mgr, node = _compile(spec)
    wmc_manager = node.wmc(log_mode=True)

    torch.manual_seed(0)
    probs = torch.rand(1, 2 * N, 10)
    probs = probs / probs.sum(-1, keepdim=True)
    a = probs[0, :N].argmax(-1).tolist()
    b = probs[0, N:].argmax(-1).tolist()
    y_true, _ = reference_forward(a, b)
    y_onehot = torch.eye(10)[torch.tensor(y_true)].unsqueeze(0)

    log_t, log_f = build_log_lit_probs(spec, probs, y_onehot=y_onehot)
    for lit in range(1, spec.nb_vars + 1):
        wmc_manager.set_literal_weight(lit, float(log_t[0, lit - 1]))
        wmc_manager.set_literal_weight(-lit, float(log_f[0, lit - 1]))
    got = torch.tensor(wmc_manager.propagate()).exp()

    # brute force: sum over every input pair whose sum matches
    expected = 0.0
    for combo in itertools.product(range(10), repeat=2 * N):
        y, _ = reference_forward(list(combo[:N]), list(combo[N:]))
        if y == y_true:
            p = 1.0
            for pos, d in enumerate(combo):
                p *= float(probs[0, pos, d])
            expected += p
    assert got.item() == pytest.approx(expected, rel=1e-4)
