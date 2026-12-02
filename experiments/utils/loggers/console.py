import logging
from typing import Any, Optional

from .base import MetricsLogger


class ConsoleLogger(MetricsLogger):
    """Console logger implementation using Python's logging module."""

    def __init__(self, name: Optional[str] = None, level: int = logging.INFO):
        """Initialize the console logger.

        Args:
            name: Logger name (default: None, uses root logger)
            level: Logging level (default: INFO)

        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)

        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setLevel(level)
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def log_metrics(
        self, metrics: dict[str, Any], step: Optional[int] = None, prefix: str = ""
    ) -> None:
        """Log metrics to console.

        Args:
            metrics: Dictionary of metric names to values
            step: Current step/iteration number
            prefix: Optional prefix for metric names

        """
        keys = list(metrics.keys())
        values_str = [
            metrics[k] if not isinstance(metrics[k], float) else f"{metrics[k]:.2f}"
            for k in keys
        ]
        metrics_str = " | ".join(f"{k}: {v}" for k, v in zip(keys, values_str))
        if prefix:
            metrics_str = f"[{prefix}] {metrics_str}"
        msg = f"Step {step}: {metrics_str}" if step is not None else metrics_str
        self.logger.info(msg)

    def close(self) -> None:
        """No cleanup needed for console logger."""
