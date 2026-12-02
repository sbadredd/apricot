"""Basic correctness tests for the MNISTMul factor programs.

These verify the multiplication encoding *before* any apricot/fuzzy training script is
built: that the clause programs agree with their truth tables, that the reference
long-multiplication matches Python's ``*``, and — most importantly — that the dense
WMC over the factors implements ``P(Y = y | A, B)`` exactly (1 for the true product,
0 otherwise, and the carries marginalize to a unique consistent assignment).
"""

from __future__ import annotations

import itertools

import torch

from experiments.mnistmul.programs import (
    DIGIT_DOMAIN,
    MulClauseProgram,
    a_varname,
    assignment_from_digits,
    b_varname,
    c_varname,
    carry_domains,
    count_violated_constraints,
    dense_joint_wmc,
    dense_program_log_wmc,
    digits_to_number,
    fuzzy_output_marginals,
    get_constraints_factors,
    number_to_digits,
    reference_forward,
    y_varname,
)


def _all_digit_numbers(N: int):
    """Yield every list of N digits (LSB first), i.e. every N-digit number 0..10^N-1."""
    return itertools.product(range(10), repeat=N)


# ---------------------------------------------------------------------------
# Reference long-multiplication
# ---------------------------------------------------------------------------
def test_reference_forward_matches_python_multiplication():
    for N in (1, 2):
        for a_digits in _all_digit_numbers(N):
            for b_digits in _all_digit_numbers(N):
                a = digits_to_number(list(a_digits))
                b = digits_to_number(list(b_digits))
                y, c = reference_forward(list(a_digits), list(b_digits))
                assert digits_to_number(y) == a * b
                assert len(y) == 2 * N and len(c) == 2 * N - 1


def test_carry_bounds_are_respected():
    """Every reachable carry stays within the declared per-position domain."""
    for N in (1, 2):
        dims = carry_domains(N)
        for a_digits in _all_digit_numbers(N):
            for b_digits in _all_digit_numbers(N):
                _, c = reference_forward(list(a_digits), list(b_digits))
                for k, val in enumerate(c):
                    assert 0 <= val < dims[k], (N, k, val, dims[k])


# ---------------------------------------------------------------------------
# Truth tables agree with the clause programs
# ---------------------------------------------------------------------------
def _check_table_matches_program(factor, indices, N):
    k = int(factor.desc.rsplit("_", 1)[1])  # desc = f"mul_clause_{k}"
    prog = MulClauseProgram(k, N)
    names = factor.names
    for combo in indices:
        assignment = dict(zip(names, combo))
        assert bool(factor.tensor[combo]) == prog(assignment), (prog.k, assignment)


def test_truth_tables_match_programs_exhaustive_n1():
    """N=1 tables are tiny -> check every entry against the clause program."""
    for factor in get_constraints_factors(1):
        dims = list(factor.tensor.shape)
        _check_table_matches_program(
            factor, itertools.product(*[range(d) for d in dims]), N=1
        )


def test_truth_tables_match_programs_sampled_n2():
    """N=2 middle table is ~10^7 entries -> sample random indices instead of enumerating."""
    g = torch.Generator().manual_seed(0)
    for factor in get_constraints_factors(2):
        dims = list(factor.tensor.shape)
        samples = [
            tuple(int(torch.randint(d, (1,), generator=g)) for d in dims)
            for _ in range(3000)
        ]
        _check_table_matches_program(factor, samples, N=2)


def test_factor_scope_domains():
    """A/B/Y variables have domain 10; carries use the declared carry domains."""
    # Dense truth tables only fit for small N (middle clause ~10^(2N)); apricot handles larger N.
    for N in (1, 2):
        carry_dims = carry_domains(N)
        for factor in get_constraints_factors(N):
            for name, size in zip(factor.names, factor.tensor.shape):
                if name.startswith("c"):
                    assert size == carry_dims[int(name[1:])]
                else:
                    assert size == DIGIT_DOMAIN


def test_number_of_factors():
    # Dense truth tables only fit for small N; apricot builds larger N in TT form.
    for N in (1, 2):
        assert len(get_constraints_factors(N)) == 2 * N


# ---------------------------------------------------------------------------
# The ground-truth assignment satisfies every clause
# ---------------------------------------------------------------------------
def test_ground_truth_assignment_has_no_violations():
    for N in (1, 2):
        for a_digits in _all_digit_numbers(N):
            for b_digits in _all_digit_numbers(N):
                assignment = assignment_from_digits(list(a_digits), list(b_digits))
                assert count_violated_constraints(assignment, N) == 0


def test_wrong_output_digit_causes_a_violation():
    N = 2
    a_digits, b_digits = [3, 1], [2, 4]  # A=13, B=42
    assignment = assignment_from_digits(a_digits, b_digits)
    # Flip one output digit -> at least one clause must be violated.
    assignment[y_varname(0)] = (assignment[y_varname(0)] + 1) % 10
    assert count_violated_constraints(assignment, N) >= 1


# ---------------------------------------------------------------------------
# Dense WMC implements P(Y = y | A, B) exactly
# ---------------------------------------------------------------------------
def _named_probs(N, a_digits, b_digits, y_digits, carry_dims):
    """Build a batch-of-1 named_probs: one-hot A/B/Y, all-ones (marginalized) carries."""
    probs: dict[str, torch.Tensor] = {}

    def onehot(v, d):
        t = torch.zeros(1, d)
        t[0, v] = 1.0
        return t

    for i in range(N):
        probs[a_varname(i)] = onehot(a_digits[i], DIGIT_DOMAIN)
        probs[b_varname(i)] = onehot(b_digits[i], DIGIT_DOMAIN)
    for k in range(2 * N):
        probs[y_varname(k)] = onehot(y_digits[k], DIGIT_DOMAIN)
    for k in range(2 * N - 1):
        probs[c_varname(k)] = torch.ones(1, carry_dims[k])  # marginalize the carry
    return probs


def test_joint_wmc_is_one_for_true_product_zero_for_false():
    """Exact joint WMC (what apricot compiles) == P(Y=y | A,B): 1 for true, 0 for false."""
    N = 2
    factors = get_constraints_factors(N)
    carry_dims = carry_domains(N)
    # A representative subset of (A, B) pairs (an einsum per pair; full 10^4 is slow).
    subset = [(a, b) for a in range(0, 100, 7) for b in range(0, 100, 11)]
    for a, b in subset:
        a_digits, b_digits = number_to_digits(a, N), number_to_digits(b, N)
        y_true, _ = reference_forward(a_digits, b_digits)
        probs = _named_probs(N, a_digits, b_digits, y_true, carry_dims)
        wmc = dense_joint_wmc(factors, probs)
        # Exactly one (Y, C) assignment is consistent -> WMC == 1.
        assert torch.allclose(wmc, torch.ones(1), atol=1e-5), (a, b, float(wmc))
        # A wrong product digit -> no consistent assignment -> WMC == 0.
        y_wrong = list(y_true)
        y_wrong[0] = (y_wrong[0] + 1) % 10
        probs_wrong = _named_probs(N, a_digits, b_digits, y_wrong, carry_dims)
        wmc_wrong = dense_joint_wmc(factors, probs_wrong)
        assert torch.allclose(wmc_wrong, torch.zeros(1), atol=1e-6), float(wmc_wrong)


def test_joint_wmc_marginalizes_output_to_one():
    """With A,B one-hot and Y *and* C marginalized, the exact WMC sums to 1."""
    N = 2
    factors = get_constraints_factors(N)
    carry_dims = carry_domains(N)
    a_digits, b_digits = [7, 9], [8, 9]  # A=97, B=98
    y_true, _ = reference_forward(a_digits, b_digits)
    probs = _named_probs(N, a_digits, b_digits, y_true, carry_dims)
    for k in range(2 * N):
        probs[y_varname(k)] = torch.ones(1, DIGIT_DOMAIN)  # marginalize outputs too
    wmc = dense_joint_wmc(factors, probs)
    assert torch.allclose(wmc, torch.ones(1), atol=1e-5), float(wmc)


def test_fuzzy_product_overcounts_shared_carries():
    """Document the fuzzy gap: per-factor product != exact joint WMC (shared carries).

    The carries are marginalized latent variables shared by adjacent clauses, so the
    fuzzy product-t-norm double-counts them and exceeds the exact WMC of 1. This is the
    semantic gap that apricot's joint compilation closes.
    """
    N = 2
    factors = get_constraints_factors(N)
    carry_dims = carry_domains(N)
    a_digits, b_digits = [3, 1], [2, 4]  # A=13, B=42
    y_true, _ = reference_forward(a_digits, b_digits)
    probs = _named_probs(N, a_digits, b_digits, y_true, carry_dims)
    exact = dense_joint_wmc(factors, probs)
    fuzzy = dense_program_log_wmc(factors, probs).exp()
    assert torch.allclose(exact, torch.ones(1), atol=1e-5)
    assert (fuzzy > exact + 0.5).item(), (float(exact), float(fuzzy))  # strictly larger


def _named_probs_for_marginals(N, a_digits, b_digits, carry_dims):
    """Inputs one-hot (perfectly confident net); outputs/carries all-ones (kept/marginalized)."""
    probs: dict[str, torch.Tensor] = {}

    def onehot(v, d):
        t = torch.zeros(1, d)
        t[0, v] = 1.0
        return t

    for i in range(N):
        probs[a_varname(i)] = onehot(a_digits[i], DIGIT_DOMAIN)
        probs[b_varname(i)] = onehot(b_digits[i], DIGIT_DOMAIN)
    for k in range(2 * N):
        probs[y_varname(k)] = torch.ones(1, DIGIT_DOMAIN)
    for k in range(2 * N - 1):
        probs[c_varname(k)] = torch.ones(1, carry_dims[k])
    return probs


def test_exact_output_marginals_are_certain():
    """With confident inputs, the exact joint marginals put all mass on the true digits."""
    N = 2
    factors = get_constraints_factors(N)
    carry_dims = carry_domains(N)
    a_digits, b_digits = [3, 1], [2, 4]  # A=13, B=42 -> 546
    y_true, _ = reference_forward(a_digits, b_digits)
    probs = _named_probs_for_marginals(N, a_digits, b_digits, carry_dims)
    for k in range(2 * N):
        g = dense_joint_wmc(factors, probs, keep_name=y_varname(k))[0]
        p = g / g.sum()
        assert int(p.argmax()) == y_true[k]
        assert p[y_true[k]] > 0.999


def test_fuzzy_output_marginals_exhibit_carry_bias():
    """The renormalized per-factor (fuzzy) marginals are biased on shared-carry digits.

    For A=13, B=42 (product 546) with a perfectly confident network:
    * Y0 (leaf clause f0) is recovered exactly -> p=1;
    * Y1, Y2 (middle clauses, shared carries) spread to p=1/9 on the true digit;
    * Y3 (top clause f3: C2=Y3, C2 free) is uniform -> p=1/10.
    This is the documented, accepted limitation of the fuzzy baseline (option 1).
    """
    N = 2
    factors = get_constraints_factors(N)
    carry_dims = carry_domains(N)
    a_digits, b_digits = [3, 1], [2, 4]
    y_true, _ = reference_forward(a_digits, b_digits)  # [6, 4, 5, 0]
    probs = _named_probs_for_marginals(N, a_digits, b_digits, carry_dims)
    fuzzy = fuzzy_output_marginals(factors, probs, N)[0]  # (4, 10)

    # Valid distributions.
    assert torch.allclose(fuzzy.sum(dim=-1), torch.ones(2 * N), atol=1e-5)
    # Per-digit bias, exactly as the README predicts.
    assert torch.allclose(fuzzy[0, y_true[0]], torch.tensor(1.0), atol=1e-4)
    assert torch.allclose(fuzzy[1, y_true[1]], torch.tensor(1.0 / 9.0), atol=1e-4)
    assert torch.allclose(fuzzy[2, y_true[2]], torch.tensor(1.0 / 9.0), atol=1e-4)
    assert torch.allclose(fuzzy[3, y_true[3]], torch.tensor(1.0 / 10.0), atol=1e-4)


def test_number_digit_roundtrip():
    for x in (0, 5, 42, 9801, 999999):
        nd = max(1, len(str(x)))
        assert digits_to_number(number_to_digits(x, nd)) == x
