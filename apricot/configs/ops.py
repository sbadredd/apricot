from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Union

OpConfig = Union[
    "HattConfig",
    "RSIConfig",
    "TTRoundConfig",
    "TCIConfig",
    "HTTRoundConfig",
]


def config_to_name(
    config: OpConfig,
) -> Literal["HaTT", "RSI", "TTRound", "TCI", "HTTRound"]:
    if isinstance(config, HattConfig):
        return "HaTT"
    elif isinstance(config, HTTRoundConfig):
        return "HTTRound"
    elif isinstance(config, TTRoundConfig):
        return "TTRound"
    elif isinstance(config, RSIConfig):
        return "RSI"
    elif isinstance(config, TCIConfig):
        return "TCI"
    else:
        raise ValueError(f"Unknown config type: {type(config)}")


@dataclass
class HTTRoundConfig:
    """Hyperparameters for the HTTRound Hadamard product solver.

    ``eps`` defaults to the value ``hround`` used when it was hard-coded, so leaving it
    alone reproduces previous behaviour exactly. ``rtol`` is opt-in and switches the
    truncation rule; see :func:`symtt.linalg.truncated_svd`.
    """

    rmax: int = 1024
    eps: float = 1e-6
    rtol: Optional[float] = None


@dataclass
class TTRoundConfig:
    """Hyperparameters for the standard + TT-rounding Hadamard product solver.

    ``eps`` defaults to ``SymTT.round``'s own default, so leaving it alone reproduces
    previous behaviour exactly. ``rtol`` is opt-in.
    """

    rmax: int = 1024
    eps: float = 1e-6
    rtol: Optional[float] = None


@dataclass
class HattConfig:
    """Hyperparameters for the HaTT Hadamard product solver."""

    nswp: int = 2
    rmax: int = 1024
    eps: float = 1e-10
    oversample: int = 20
    sketch_type: str = "TT"
    noise_type: str = "rademacher"
    orthogonalize_sketch: bool = True
    normalize_compression: bool = True


@dataclass
class RSIConfig:
    """Hyperparameters for the RSI Hadamard product solver."""

    rmax: int = 1024
    eps: float = 0.0
    oversample: int = 50
    open_sites: int = 2
    num_sweeps: int = 2
    sketch_type: str = "KRP"
    noise_type: str = "gaussian"
    normalize_compression: bool = True
    extract_sweep_scale: bool = True


@dataclass
class TCIConfig:
    """Hyperparameters for the TCI Hadamard product solver."""

    rmax: int = 1024
    eps: float = 1e-6
    num_sweeps: int = 2
    open_sites: int = 2
    maxvol_selection: str = "maxvol"
    skip_orthogonalization: bool = False
    stabilize_maxvol: bool = True
    extract_sweep_scale: bool = True
