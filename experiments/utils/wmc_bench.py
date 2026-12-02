"""Shared protocol for the weighted-model-count (WMC) fidelity metric.

Motivation: the unweighted model count is a single linear functional of the compiled
tensor — its inner product with the all-ones vector — so signed truncation errors can
cancel in it, and on *functional* programs a method can even count exactly while its
conditional readout is useless. The WMC
error probes the same artefact against many weight vectors instead of one.

Protocol (shared by every ``bench_compile`` / ``eval_mc`` that reports the metric):

* ``K = 64`` weight draws; each **non-auxiliary** variable (network-predicted inputs,
  and the output variables where the program has them) gets an independent
  ``Dirichlet(1)`` draw — uniform on its probability simplex. Auxiliary latents
  (carries, running sums, partial products, ``S``/``T`` chains) keep weight 1, i.e.
  stay marginalized, exactly as during training.
* One **fixed seed**, so every method is evaluated against the *same* draws — the
  sampling is deterministic on CPU/float64 given ``(seed, var order, dims)``. Pass the
  variables in a canonical order.
* The reference is the **SDD** where it compiles (exact by construction); where it does
  not, the WMC cell stays empty and only the closed-form unweighted MC error is
  reported.
* One number per cell: the **median over draws of the ratio** ``WMC_method / WMC_sdd``
  (scale-free, keeps the sign of the bias, robust to a single unlucky draw), plus the
  median absolute log-error as the secondary quantity.
"""

from __future__ import annotations

import math

import torch

K_DRAWS = 64
SEED = 0


def sample_dirichlet_weights(
    var_dims: list[tuple[str, int]], k: int = K_DRAWS, seed: int = SEED
) -> dict[str, torch.Tensor]:
    """``{name: (k, dim) float64}`` — i.i.d. Dirichlet(1) rows per variable.

    Deterministic given ``(seed, var_dims)`` **including the order** of ``var_dims``:
    pass the variables in a canonical order so different processes (e.g. the spawned
    SDD worker and the parent) sample identical draws. CPU only.
    """
    g = torch.Generator().manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    for name, dim in var_dims:
        e = -torch.rand(k, dim, generator=g, dtype=torch.float64).log()
        out[name] = e / e.sum(-1, keepdim=True)
    return out


def summarize_vs_ref(log_wmc: list[float], log_wmc_ref: list[float]) -> dict[str, float]:
    """Median ratio and median |log error| of per-draw log-WMCs against the reference."""
    d = sorted(a - b for a, b in zip(log_wmc, log_wmc_ref))
    n = len(d)
    med = d[n // 2] if n % 2 else 0.5 * (d[n // 2 - 1] + d[n // 2])
    abs_d = sorted(abs(x) for x in d)
    med_abs = abs_d[n // 2] if n % 2 else 0.5 * (abs_d[n // 2 - 1] + abs_d[n // 2])
    return {
        "wmc_ratio_median": math.exp(med),
        "wmc_logerr_median": med_abs,
        "wmc_logerr_max": abs_d[-1],
    }
