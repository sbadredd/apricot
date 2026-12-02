from __future__ import annotations

import torch


def binary_auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Binary AUROC via trapezoidal integration of the ROC curve.

    Higher `scores` should indicate higher likelihood of the positive class
    (label == 1). Returns NaN if only one class is present in `labels`.
    """
    scores = scores.detach().flatten().to(torch.float64)
    labels = labels.detach().flatten().to(torch.float64)
    n_pos = int(labels.sum().item())
    n_neg = int(labels.numel() - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = torch.argsort(scores, descending=True)
    sorted_labels = labels[order]
    tp = torch.cumsum(sorted_labels, dim=0)
    fp = torch.cumsum(1.0 - sorted_labels, dim=0)
    tpr = torch.cat([torch.zeros(1, dtype=tp.dtype), tp / n_pos])
    fpr = torch.cat([torch.zeros(1, dtype=fp.dtype), fp / n_neg])
    return torch.trapz(tpr, fpr).item()


def permuted_concept_acc(confusion: torch.Tensor) -> float:
    """Best per-class accuracy over all relabellings, via Hungarian assignment.

    ``confusion[t, p]`` counts cells whose true class is ``t`` and predicted class ``p``.
    Used where the supervision is invariant under relabelling the concept space, so the
    network can only recover concepts up to a bijection: visual-sudoku classification is
    trained on puzzle validity alone, which is unchanged by permuting the nine digits.
    Matching is solved once over the pooled confusion matrix, not per batch or per puzzle,
    because the encoder learns a single labelling.

    Mirrors ``experiments/clevr/methods.py::permuted_concept_acc``.
    """
    from scipy.optimize import linear_sum_assignment

    c = confusion.detach().cpu().numpy()
    row, col = linear_sum_assignment(-c)
    return float(c[row, col].sum() / max(c.sum(), 1))
