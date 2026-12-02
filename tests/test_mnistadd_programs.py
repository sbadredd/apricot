"""Validation of the MNISTAdd factor program.

1. Reference semantics: ``reference_forward`` really computes ``A + B``.
2. Soundness / uniqueness: the true assignment satisfies every clause, and no other
   assignment of the latents does (checked via the joint WMC being a probability).
3. Exactness: the joint WMC marginals under confident inputs are one-hot at the true
   sum digits, and the joint model count is ``10 ** (2N)``.
4. Fuzzy bias: the per-factor marginals are exact for ``Y_0`` but *not* for the higher
   digits, and carry no information at all about ``Y_N``.
"""

from __future__ import annotations

import itertools

import pytest
import torch

from apricot.ordering import cost_sigma
from experiments.mnistadd.programs import (
    a_varname,
    assignment_from_digits,
    b_varname,
    c_varname,
    count_violated,
    dense_joint_wmc,
    digits_to_number,
    fixed_var_order,
    fuzzy_output_marginals,
    get_factors,
    latent_domains,
    number_to_digits,
    reference_forward,
    y_varname,
)


def _onehot_named_probs(a_digits, b_digits, N):
    """``named_probs`` with confident inputs, all-ones for outputs and carries."""
    named = {}
    for i in range(N):
        named[a_varname(i)] = torch.eye(10)[a_digits[i]].unsqueeze(0)
        named[b_varname(i)] = torch.eye(10)[b_digits[i]].unsqueeze(0)
    for name, dim in latent_domains(N).items():
        named[name] = torch.ones(1, dim)
    return named


# ---------------------------------------------------------------------------
# 1. Reference semantics
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N", [1, 2, 4])
def test_reference_forward_computes_the_sum(N):
    torch.manual_seed(0)
    for _ in range(200):
        a = torch.randint(0, 10, (N,)).tolist()
        b = torch.randint(0, 10, (N,)).tolist()
        y, c = reference_forward(a, b)
        assert len(y) == N + 1 and len(c) == N
        assert all(v in (0, 1) for v in c)
        assert digits_to_number(y) == digits_to_number(a) + digits_to_number(b)


def test_number_digits_roundtrip():
    for x in (0, 7, 19, 12345):
        assert digits_to_number(number_to_digits(x, 6)) == x


# ---------------------------------------------------------------------------
# 2. Structure
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N", [1, 2, 4, 15])
def test_factor_shapes_and_order(N):
    factors = get_factors(N)
    assert len(factors) == N + 1
    # every clause is a small table: at most 10*10*2*10*2
    assert max(f.tensor.numel() for f in factors) <= 4000
    order = fixed_var_order(N)
    assert len(order) == len(set(order)) == 4 * N + 1
    # the chain order needs no identity cores: every clause's scope is contiguous
    assert cost_sigma(order, [f.names for f in factors]) == 0


@pytest.mark.parametrize("N", [1, 2, 3])
def test_true_assignment_satisfies_every_clause(N):
    factors = get_factors(N)
    for combo in itertools.product(range(10), repeat=2 * N) if N <= 2 else [
        tuple(torch.randint(0, 10, (2 * N,)).tolist()) for _ in range(500)
    ]:
        asg = assignment_from_digits(list(combo[:N]), list(combo[N:]))
        assert count_violated(asg, factors) == 0


@pytest.mark.parametrize("N", [1, 2])
def test_perturbed_assignment_violates_a_clause(N):
    factors = get_factors(N)
    asg = assignment_from_digits([3] * N, [8] * N)
    for k in range(N + 1):
        bad = dict(asg)
        bad[y_varname(k)] = (bad[y_varname(k)] + 1) % 10
        assert count_violated(bad, factors) > 0
    for i in range(N):
        bad = dict(asg)
        bad[c_varname(i)] = 1 - bad[c_varname(i)]
        assert count_violated(bad, factors) > 0


# ---------------------------------------------------------------------------
# 3. Exact joint semantics
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N", [1, 2, 3])
def test_joint_marginals_are_onehot_at_the_true_digits(N):
    factors = get_factors(N)
    torch.manual_seed(0)
    for _ in range(20):
        a = torch.randint(0, 10, (N,)).tolist()
        b = torch.randint(0, 10, (N,)).tolist()
        named = _onehot_named_probs(a, b, N)
        y_true, _ = reference_forward(a, b)
        for k in range(N + 1):
            marg = dense_joint_wmc(factors, named, keep_name=y_varname(k))[0]
            assert torch.allclose(marg, torch.eye(10)[y_true[k]], atol=1e-5), (
                f"N={N} k={k} a={a} b={b} marg={marg}"
            )


@pytest.mark.parametrize("N", [1, 2])
def test_joint_model_count(N):
    """With uniform (weight-1) inputs the joint WMC counts models: exactly 10**(2N)."""
    factors = get_factors(N)
    named = {n: torch.ones(1, 10) for n in
             [a_varname(i) for i in range(N)] + [b_varname(i) for i in range(N)]}
    for name, dim in latent_domains(N).items():
        named[name] = torch.ones(1, dim)
    mc = dense_joint_wmc(factors, named)[0].item()
    assert mc == pytest.approx(10.0 ** (2 * N), rel=1e-5)


# ---------------------------------------------------------------------------
# 4. Fuzzy bias
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("N", [2, 3])
def test_fuzzy_is_exact_on_y0_and_blind_on_the_top_digit(N):
    factors = get_factors(N)
    a = [9] * N
    b = [3] * N
    named = _onehot_named_probs(a, b, N)
    y_true, _ = reference_forward(a, b)
    fuzzy = fuzzy_output_marginals(factors, named, N)[0]

    # Y_0's clause has no incoming carry, so marginalizing C_0 loses nothing.
    assert torch.allclose(fuzzy[0], torch.eye(10)[y_true[0]], atol=1e-5)
    # Y_N's clause is [C_{N-1} == Y_N] alone: C is marginalized uniformly over {0, 1}.
    assert torch.allclose(fuzzy[N], torch.tensor([0.5, 0.5] + [0.0] * 8), atol=1e-5)
    # A middle digit spreads over the two possible incoming carries -> not one-hot.
    assert fuzzy[1].max().item() < 0.9


@pytest.mark.parametrize("N", [2, 3])
def test_fuzzy_differs_from_the_exact_joint(N):
    """The point of the baseline: per-factor marginalization is a real approximation."""
    factors = get_factors(N)
    torch.manual_seed(0)
    a = torch.randint(0, 10, (N,)).tolist()
    b = torch.randint(0, 10, (N,)).tolist()
    named = _onehot_named_probs(a, b, N)
    fuzzy = fuzzy_output_marginals(factors, named, N)[0]
    exact = torch.stack([
        dense_joint_wmc(factors, named, keep_name=y_varname(k))[0] for k in range(N + 1)
    ])
    exact = exact / exact.sum(-1, keepdim=True)
    assert (fuzzy - exact).abs().max().item() > 0.1
