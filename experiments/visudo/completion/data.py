from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.data import TensorDataset


def get_datasets(
    data_dir: str | Path, test_pct: float = 0.1
) -> tuple[TensorDataset, TensorDataset]:
    """Returns train and test datasets for the visudo completion task.

    Each data tuple contains:
    - X_im: Input image puzzle (partially filled, some cells zeroed out), shape [N, 81, 1, 28, 28]
    - is_input: Binary mask indicating which cells are given, shape [N, 9, 9]
    - Y: Ground truth complete solution, shape [N, 9, 9, 9]
    """
    with open(os.path.join(data_dir, "features.pt"), "rb") as f:
        X_in = torch.load(f)
    with open(os.path.join(data_dir, "features_img.pt"), "rb") as f:
        Ximg_in = torch.load(f)
    with open(os.path.join(data_dir, "labels.pt"), "rb") as f:
        Y_in = torch.load(f)
    # with open(os.path.join(data_dir, "perm.pt"), "rb") as f:
    #     perm = torch.load(f)
    N = X_in.size(0)
    n_train = int(N * (1.0 - test_pct))
    X, Ximg, Y, is_input = process_inputs(X_in, Ximg_in, Y_in, 9)
    train_set = TensorDataset(Ximg[:n_train], is_input[:n_train], Y[:n_train])
    test_set = TensorDataset(Ximg[n_train:], is_input[n_train:], Y[n_train:])
    return train_set, test_set


def process_inputs(X, Ximg, Y, boardSz):
    is_input = X.sum(dim=3).sign().int()  # [N, 9, 9]

    Ximg = Ximg.flatten(start_dim=1, end_dim=2)
    Ximg = Ximg.unsqueeze(2).float()

    # Y: [N, 9, 9, 9] (one-hot)
    return X, Ximg, Y, is_input
