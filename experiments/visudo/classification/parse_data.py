import os
from typing import Tuple

import numpy as np
import torch

OPTIONS_FILENAME = "options.json"

SOURCE_DIR = "data/ViSudo-PC"

MNIST_DIMENSION = 28


def _load_partition(
    data_dir: str, partition: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = np.loadtxt(
        os.path.join(data_dir, f"{partition}_puzzle_pixels.txt"),
        delimiter="\t",
        dtype=float,
    )
    puzzle_labels_str = np.loadtxt(
        os.path.join(data_dir, f"{partition}_puzzle_labels.txt"),
        delimiter="\t",
        dtype=str,
    )
    # puzzle_labels are 2-column one-hots ("1\t0" = valid, "0\t1" = invalid).
    # argmax over columns: 0 -> valid, 1 -> invalid. We store 1 = valid, 0 = invalid.
    puzzle_labels = 1 - puzzle_labels_str.astype(int).argmax(axis=1)
    # cell_labels are the true digit of every cell, as "mnist_<d>" with d in 0..N-1.
    # They are never used for training — only to score concept accuracy.
    cell_labels_str = np.loadtxt(
        os.path.join(data_dir, f"{partition}_cell_labels.txt"),
        delimiter="\t",
        dtype=str,
    )
    cell_labels = np.char.replace(cell_labels_str, "mnist_", "").astype(int)
    return features, puzzle_labels, cell_labels


class PuzzleDataset(torch.utils.data.Dataset):
    """ViSudo-PC binary classification dataset.

    Each item yields:
    - grids: (N*N, 28*28) MNIST images for each cell of the puzzle.
    - label: scalar long tensor, 1 if the puzzle is a valid sudoku, 0 otherwise.
    - cells: (N*N,) long tensor, the true digit of each cell in 0..N-1. Supervision is
      puzzle-level only, so these are for the concept-accuracy metric, never for training.
    """

    def __init__(
        self, dataset_dir: str, partition: str, N: int = 9, use_negative: bool = True
    ):
        super().__init__()
        features, puzzle_labels, cell_labels = _load_partition(dataset_dir, partition)
        self.features = torch.tensor(features, dtype=torch.float)
        self.labels = torch.tensor(puzzle_labels, dtype=torch.long)
        self.cell_labels = torch.tensor(cell_labels, dtype=torch.long)
        if not use_negative:
            keep = self.labels == 1
            self.features = self.features[keep]
            self.labels = self.labels[keep]
            self.cell_labels = self.cell_labels[keep]
        self.N = N

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        grids = self.features[index].reshape(
            self.N * self.N, MNIST_DIMENSION * MNIST_DIMENSION
        )
        return grids, self.labels[index], self.cell_labels[index]


def get_datasets(
    split: int,
    numTrain: str = "00100",
    basepath: str = ".",
    dimension: int = 9,
    overlap: str = "0.00",
    use_negative_train: bool = True,
) -> Tuple[PuzzleDataset, PuzzleDataset, PuzzleDataset]:
    spl = f"{split:02d}"
    data_dir = os.path.join(
        basepath,
        SOURCE_DIR,
        f"ViSudo-PC_dimension::{dimension}_datasets::mnist_strategy::simple",
        f"dimension::{dimension}",
        "datasets::mnist",
        "strategy::simple",
        "strategy::simple",
        f"numTrain::{numTrain}",
        "numTest::00100",
        "numValid::00100",
        "corruptChance::0.50",
        f"overlap::{overlap}",
        f"split::{spl}",
    )
    train = PuzzleDataset(data_dir, "train", dimension, use_negative=use_negative_train)
    valid = PuzzleDataset(data_dir, "valid", dimension)
    test = PuzzleDataset(data_dir, "test", dimension)
    return train, valid, test
