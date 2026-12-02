"""Validation of the CLEVR programs: both factor sets against their exact references."""

from __future__ import annotations

import math

import pytest
import torch

from experiments.clevr import cnf as clevr_cnf
from experiments.clevr.programs import (
    build_named_probs,
    count_dist_dp,
    count_models_exact,
    dense_joint_wmc,
    fuzzy_log_wmc,
    get_factors,
    joint_key_probs,
    log_mc_exact,
    ones_attr_probs,
    permanent_dp,
    y_varname,
)


def _random_attrs(m: int, attrs, seed: int = 0) -> list[torch.Tensor]:
    """Random per-attribute softmaxes, shape ``(1, m, n_a)`` each."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for n in attrs:
        p = torch.rand(1, m, n, generator=g, dtype=torch.float64)
        out.append(p / p.sum(-1, keepdim=True))
    return out


# every D is exercised in several factorizations, to check the encoding is equivalent
FACTORIZATIONS = [[12], [3, 4], [2, 6], [2, 2, 3]]


@pytest.mark.parametrize("attrs", [[4], [2, 2], [6], [2, 3], [5], [12], [3, 4], [2, 2, 3]])
@pytest.mark.parametrize("m", [2, 3, 4])
def test_diff_model_count(m: int, attrs) -> None:
    """Unweighted MC of the pairwise conjunction is the falling factorial."""
    factors = get_factors(m, attrs, "diff")
    named = build_named_probs(ones_attr_probs(m, attrs), m, attrs, "diff")
    got = float(dense_joint_wmc(factors, named))
    assert math.isclose(math.log(got), log_mc_exact(m, attrs, "diff"), rel_tol=1e-9)


@pytest.mark.parametrize("attrs", [[3], [4], [2, 2], [6], [2, 3]])
@pytest.mark.parametrize("m", [2, 3])
def test_count_model_count(m: int, attrs) -> None:
    """Every key assignment extends to exactly one model, so the MC is ``D ** m``."""
    factors = get_factors(m, attrs, "countdiff")
    named = build_named_probs(ones_attr_probs(m, attrs), m, attrs, "countdiff")
    got = float(dense_joint_wmc(factors, named))
    assert math.isclose(math.log(got), log_mc_exact(m, attrs, "countdiff"), rel_tol=1e-9)


@pytest.mark.parametrize("attrs", [[3], [4], [2, 2], [2, 3]])
@pytest.mark.parametrize("m", [2, 3])
def test_count_output_distribution(m: int, attrs) -> None:
    """Per-value MC of ``Y`` matches ``falling(D,t) * S(m,t)``."""
    factors = get_factors(m, attrs, "countdiff")
    named = build_named_probs(ones_attr_probs(m, attrs), m, attrs, "countdiff")
    got = dense_joint_wmc(factors, named, keep_name=y_varname())[0]
    want = torch.tensor(count_models_exact(m, attrs), dtype=torch.float64)
    assert torch.allclose(got, want, rtol=1e-9)


@pytest.mark.parametrize("attrs", [[5], [2, 3], [6], [2, 2, 3], [3, 4]])
@pytest.mark.parametrize("m", [3, 4])
def test_permanent_dp_matches_dense(m: int, attrs) -> None:
    """The subset DP reproduces the weighted all-different WMC."""
    ap = _random_attrs(m, attrs)
    factors = get_factors(m, attrs, "diff")
    named = build_named_probs(ap, m, attrs, "diff")
    assert math.isclose(
        float(dense_joint_wmc(factors, named)),
        permanent_dp(joint_key_probs(ap)[0]), rel_tol=1e-9
    )


@pytest.mark.parametrize("attrs", [[3], [4], [2, 2], [2, 3]])
@pytest.mark.parametrize("m", [2, 3])
def test_count_dist_dp_matches_dense(m: int, attrs) -> None:
    """The distinct-count DP reproduces the weighted distribution over ``Y``."""
    ap = _random_attrs(m, attrs)
    factors = get_factors(m, attrs, "countdiff")
    named = build_named_probs(ap, m, attrs, "countdiff")
    got = dense_joint_wmc(factors, named, keep_name=y_varname())[0]
    assert torch.allclose(got, count_dist_dp(joint_key_probs(ap)[0]), rtol=1e-9, atol=1e-12)
    assert math.isclose(float(got.sum()), 1.0, rel_tol=1e-9)


@pytest.mark.parametrize("m,attrs,program,layout", [
    (3, [4], "diff", "object_major"), (4, [5], "diff", "object_major"),
    (3, [2, 2], "diff", "object_major"), (3, [2, 2], "diff", "attribute_major"),
    (4, [3, 4], "diff", "attribute_major"), (3, [2, 2, 3], "diff", "object_major"),
    (3, [3], "countdiff", "object_major"), (2, [4], "countdiff", "object_major"),
    (3, [2, 2], "countdiff", "object_major"), (2, [2, 3], "countdiff", "attribute_major"),
])
def test_cnf_model_count(m: int, attrs, program: str, layout: str) -> None:
    """The CNF encoding has exactly the model count the program does."""
    pysdd = pytest.importorskip("pysdd.sdd")
    spec = clevr_cnf.build_cnf(m, attrs, program, layout)
    vtree = pysdd.Vtree(var_count=spec.nb_vars,
                        var_order=clevr_cnf.literal_order(spec),
                        vtree_type="balanced")
    mgr = pysdd.SddManager.from_vtree(vtree)
    mgr.auto_gc_and_minimize_off()
    node = mgr.true()
    for clause in spec.clauses:
        disj = mgr.false()
        for x in clause:
            disj = disj | mgr.literal(x)
        node = node & disj
    got = mgr.global_model_count(node)
    assert math.isclose(math.log(got), log_mc_exact(m, attrs, program), rel_tol=1e-9)


@pytest.mark.parametrize("attrs", [[4], [2, 2], [3, 4]])
@pytest.mark.parametrize("m", [3, 4])
def test_fuzzy_overcounts(m: int, attrs) -> None:
    """Fuzzy's product of per-clause WMCs is an over-count, never the truth."""
    factors = get_factors(m, attrs, "diff")
    named = build_named_probs(ones_attr_probs(m, attrs), m, attrs, "diff")
    fuzzy = float(fuzzy_log_wmc(factors, named))
    assert fuzzy > log_mc_exact(m, attrs, "diff") + 1e-6
