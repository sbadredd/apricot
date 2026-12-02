from collections.abc import Mapping
from typing import Any, Optional

import wandb

from .base import MetricsLogger


class WandBLogger(MetricsLogger):
    """Weights & Biases logger implementation."""

    def __init__(
        self,
        project: str,
        entity: Optional[str] = None,
        name: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
    ):
        """Initialize the WandB logger.

        Args:
            project: Name of the W&B project
            entity: W&B entity (team or username)
            name: Name of the run
            config: Configuration dictionary to log

        """
        flat_cfg = flatten_dict(config)
        wandb.init(
            project=project,
            entity=entity,
            name=name,
            config=flat_cfg,
        )

    def log_metrics(
        self, metrics: dict[str, Any], step: Optional[int] = None, prefix: str = ""
    ) -> None:
        """Log metrics to W&B.

        Args:
            metrics: Dictionary of metric names to values
            step: Current step/iteration number
            prefix: Optional prefix for metric names

        """
        if prefix:
            metrics = {f"{prefix}/{k}": v for k, v in metrics.items()}
        wandb.log(metrics, step=step)

    def close(self) -> None:
        """Finish the W&B run."""
        wandb.finish()


def flatten_dict(d, parent_key="", sep="."):
    items = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, Mapping):
            items.update(flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v
    return items
