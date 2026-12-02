from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass
class TreeMultiplierConfig:
    """Hyperparameters for the TreeMultiplier."""

    tree_width: int = 2
    ntries: int = 3
    matchmaking: Literal["random", "rank_growth", "div", "shared_vars", "insertions"] = "random"
    double_precision: bool = False
    orthogonalize: bool = True
    extract_scale: bool = False
    start_with_standard: bool = True
    # If True, cap the merges performed in a round so the queue lands exactly on
    # `reduce_to` instead of overshooting it (a full pairing round on 13 factors
    # would otherwise leave 7).
    strict_reduce_to: bool = False
    offload_to_cpu: bool = False
    record_fuzzy: bool = False
    record_global_metrics: bool = True


@dataclass
class ProductAPRICOTConfig:
    """Hyperparameters for ProductAPRICOT."""

    eps: float = 1e-6  # Used for initial TT-SVD and for post-elimination rounding
    # Opt-in: truncate on `s_i >= rtol * s_0` instead of on relative energy, ignoring
    # `eps`. Needed only for rare-event constraints whose content sits below
    # sqrt(machine_eps) relative; see `symtt.linalg.truncated_svd`.
    rtol: Optional[float] = None
    # Opt-in: run the initial TT-SVD in float64. The float32 SVD resolves singular
    # values only to ~1e-7 relative, a hard floor under any smaller eps/rtol.
    tt_svd_double: bool = False
    reduce_to: int = 2
    rmax: int = 500
    rmax_init: int = -1  # rank for TT-SVD; if None, defaults to rmax
    rmax_exact: int = -1  # rank for exact multiplication; if None, defaults to rmax

    def __post_init__(self):
        if self.rmax_init == -1:
            self.rmax_init = self.rmax
        if self.rmax_exact == -1:
            self.rmax_exact = self.rmax
