from __future__ import annotations

import torch


def compute_structured_metrics(
    preds: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor, num_classes: int | None = None
) -> dict[str, torch.Tensor]:
    """Compute structured prediction metrics (exact_match, hamming_loss, jaccard)

    Args:
        preds (torch.Tensor): (..., N, N), predicted class indices
        mask (torch.Tensor): (..., N, N), boolean mask indicating which positions to consider in metrics
        labels (torch.Tensor): (..., N, N), true class indices
        num_classes (int | None): The number of classes for jaccard index computation

    Returns:
        dict[str, torch.Tensor]: A dictionary containing the computed metrics
    """
    # --- Hamming loss ---
    correct = (preds == labels) & mask  # Only consider positions that are concepts
    total = mask.sum(dim=(-2, -1))  # (...,)
    accuracy = correct.sum(dim=(-1, -2)) / total
    hamming_loss = 1 - accuracy  # (...,)
    # --- Exact match (all masked positions correct) ---
    cell_match = (preds == labels) | ~mask  # True if either correct or not a concept
    exact_match = cell_match.all(dim=(-1, -2)).float()  # (...,)
    # --- Jaccard index (mean IoU over classes) ---
    ious = []
    num_classes = num_classes or int(preds.max().item()) + 1
    for k in range(num_classes):
        pred_k = preds == k
        target_k = labels == k
        intersection = (pred_k & target_k & mask).sum(dim=(-1, -2)).float()
        union = ((pred_k | target_k) & mask).sum(dim=(-1, -2)).float()
        # avoid div by zero: ignore classes not present in union
        valid = union > 0
        iou_k = torch.zeros_like(union)
        iou_k[valid] = intersection[valid] / union[valid]
        ious.append(iou_k)
    jaccard = torch.stack(ious, dim=-1)  # (..., num_classes)
    jaccard = jaccard.mean(dim=-1)  # (...,)
    return {
        "hamming_loss": hamming_loss,
        "exact_match": exact_match,
        "jaccard": jaccard,
    }
