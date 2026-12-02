from __future__ import annotations

import torch


def truncate_probs(
    probs: torch.Tensor, trunc_threshold: float, greedy_fallback: bool = False
) -> torch.Tensor:
    """Truncate low-probability entries and renormalize.

    Args:
        probs: unnormalized logits or probabilities (1D).
        trunc_threshold: If > 0, will truncate the distribution to only consider entries with
            probability mass above this threshold.
        greedy_fallback: If True, will fall back to a greedy strategy (i.e., return the index
            of the maximum probability) if truncation removes all mass.
    Returns:
        Valid probability vector summing to 1.
    """
    if trunc_threshold > 0:
        mask = probs > trunc_threshold
        p_trunc = probs * mask
        Z = p_trunc.sum()
        if Z <= 0:
            if greedy_fallback:
                out = torch.zeros_like(probs)
                out[probs.argmax()] = 1.0
                return out
            else:
                return probs
        probs = p_trunc / Z
    return probs
