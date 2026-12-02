from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional


@dataclass
class PartitioningConfig:
    """Hyperparameters for ``partition_factors``.

    ``num_partitions`` overrides size-based automatic estimation when set.
    ``max_size`` is the maximum number of elements allowed in each composite
    factor (ignored when ``num_partitions`` is given).
    """

    method: Literal["random", "hg_partitioning"] = "hg_partitioning"
    max_size: float = 1e9
    num_partitions: Optional[int] = None
