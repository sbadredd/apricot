"""``contraction="ordered"`` must be exact when no rounding binds, with and without latents."""

from __future__ import annotations

import math

import pytest
import torch

from experiments.clevr.bench_compile import (
    compile_apricot,
    wmc_apricot,
    wmc_weight_dims,
)
from experiments.clevr.programs import (
    exact_count_dist,
    permanent_dp,
    x_varname,
    y_varname,
)
from experiments.utils.wmc_bench import sample_dirichlet_weights

CPU = torch.device("cpu")


@pytest.mark.parametrize("m", [3, 4, 5])
def test_ordered_diff_matches_permanent(m: int) -> None:
    """All-different, no latents: rank cap far above the exact ranks, so no truncation."""
    D = 6
    _, mod, _ = compile_apricot(m, [D], "diff", CPU, rmax=4096, contraction="ordered")
    w = sample_dirichlet_weights(wmc_weight_dims(m, [D], "diff"), k=8)
    got = wmc_apricot(mod, w, CPU)
    P = torch.stack([w[x_varname(0, i)] for i in range(m)], 1)
    for k in range(P.shape[0]):
        assert got[k] == pytest.approx(math.log(permanent_dp(P[k])), abs=1e-4)


@pytest.mark.parametrize("m", [2, 3, 4])
def test_ordered_countdiff_eliminates_latents_exactly(m: int) -> None:
    """Distinct-count with the running latents summed out during the sweep."""
    D = 4
    _, mod, _ = compile_apricot(m, [D], "countdiff", CPU, rmax=4096, contraction="ordered")
    # A latent left over must be shared by the surviving factors (the final inner product
    # sums it out); one sitting in a single factor should have been summed out already.
    latents = [n for f in mod.tt_factors for n in f.names if n.startswith(("s", "t"))]
    assert all(latents.count(n) > 1 for n in latents), latents
    w = sample_dirichlet_weights(wmc_weight_dims(m, [D], "countdiff"), k=8)
    got = wmc_apricot(mod, w, CPU)
    P = torch.stack([w[x_varname(0, i)] for i in range(m)], 1)
    wy = w[y_varname()]
    for k in range(P.shape[0]):
        ref = float((exact_count_dist(P[k]) * wy[k]).sum())
        assert got[k] == pytest.approx(math.log(ref), abs=1e-4)
