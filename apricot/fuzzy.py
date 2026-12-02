"""Fuzzy (independence-assumption) estimates used to track a TreeMultiplier run.

- :func:`xfuzzy_mc`: model-count estimate of a factor list, multiplying each group of factors
  exactly and treating groups as independent. Applied to the current factors after every
  round, it gives the ``global_fuzzy_mc`` curve of the Pareto plots.
- :func:`batch_prod_eval`: exact pointwise value of a product of factors on a batch of
  assignments (used for the model / non-model ranking metrics).
"""

from __future__ import annotations

import logging
from functools import reduce
from operator import mul
from typing import Callable, Optional

import torch
from symtt.inner_products import inner
from symtt.symbolic import SymTT

logger = logging.getLogger(__name__)


PairedMatcher = Callable[[list[SymTT], list[str]], list[list[SymTT]]]


def xfuzzy_mc(
    symtts: list[SymTT],
    var_order: list[str],
    paired_matcher: PairedMatcher,
    device: Optional[torch.device] = None,
) -> float:
    """Group 2-by-2 for exact inner product (no cost), then get the usual fuzzy MC estimate."""
    matches = paired_matcher(symtts, var_order)
    all_dims = {}
    for name in var_order:
        for ttf in symtts:
            if name in ttf.names:
                all_dims[name] = ttf.dim_of_name(name)
                break
    number_of_worlds = reduce(mul, all_dims.values(), 1.0)
    mc_probabilities = []
    for match in matches:
        match = [f.double().to(device) for f in match]
        if len(match) == 1:
            f = match[0]
            match_mc = f.marginalize().item()
            match_number_of_worlds = float(reduce(mul, f.tt.dims, 1.0))
            mc_probabilities.append(match_mc / match_number_of_worlds)
            continue
        assert len(match) == 2
        match_mc = float(inner(match, var_order).item())
        names_set = set(match[0].names) | set(match[1].names)
        match_number_of_worlds = reduce(mul, [all_dims[name] for name in names_set], 1.0)
        mc_probabilities.append(match_mc / match_number_of_worlds)
    mc = reduce(mul, mc_probabilities, number_of_worlds)
    return mc


def batch_prod_eval(
    factors: list[SymTT],
    assignments: list[dict[str, int]],
    batch_size: int = 32,
) -> torch.Tensor:
    """Batched pointwise evaluation of ``prod_f f(**a)`` for each assignment *a*.

    Uses ``SymTT.batch_eval`` to evaluate each factor over batches of
    assignments, then multiplies the per-factor results together.

    Returns:
        Tensor of shape ``(len(assignments),)`` with the product value at each
        assignment.
    """
    n = len(assignments)
    prods = torch.ones(n)
    for f in factors:
        for start in range(0, n, batch_size):
            batch = assignments[start : start + batch_size]
            named_indices = {
                name: torch.tensor([a[name] for a in batch], device=f.tt.device) for name in f.names
            }
            vals = f.batch_eval(named_indices).cpu()
            prods[start : start + len(batch)] *= vals
    return prods


