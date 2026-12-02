"""MNISTAdd dataset — the classic DeepProbLog task, built like ``experiments/mnistmul/data.py``.

The MNIST images are shuffled once (deterministically) and consumed sequentially, ``2N``
at a time, to form one example. The first ``N`` images spell the first number and the next
``N`` the second, each **least-significant digit first** (so image ``p`` of a number is its
``A_p``/``B_p``, matching ``experiments/mnistadd/programs.py``).

Each item yields:
* ``images``: ``(2N, 28, 28)`` float tensor;
* ``target``: dict with
    - ``y_digits``: ``(N+1,)`` long, sum digits ``Y_0..Y_N`` (LSB first). The sum is only
      ever represented by its digits: at ``N=100`` it is a ~10^100 integer, which no
      ``torch.long`` can hold (``number_to_digits`` runs on Python ints, which are exact);
    - ``digit_labels``: ``(2N,)`` long, true labels of the input images ordered
      ``A_0..A_{N-1}, B_0..B_{N-1}`` (LSB first), for digit-accuracy metrics.
"""

from __future__ import annotations

import os
from typing import Tuple

import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from experiments.mnistadd.programs import number_to_digits

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
DEFAULT_ROOT = "data/mnist"


def _load_mnist(root: str, train: bool) -> datasets.MNIST:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]
    )
    return datasets.MNIST(root=root, train=train, download=True, transform=transform)


def _example_groupings(num_images: int, images_per_example: int, seed: int) -> torch.Tensor:
    """Deterministic (seeded) permutation of image indices, chunked into examples."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(num_images, generator=g)
    num_examples = num_images // images_per_example
    perm = perm[: num_examples * images_per_example]
    return perm.reshape(num_examples, images_per_example)


class MNISTAddDataset(Dataset):
    """Two ``N``-digit numbers built from MNIST images; the label is their sum."""

    def __init__(self, N: int, train: bool, root: str = DEFAULT_ROOT, seed: int = 0):
        super().__init__()
        self.N = N
        self.mnist = _load_mnist(root, train)
        # Distinct group orderings for train/test so they never share a digit pairing.
        self.groups = _example_groupings(
            len(self.mnist), 2 * N, seed=seed + (0 if train else 1)
        )

    def __len__(self) -> int:
        return self.groups.shape[0]

    def _number(self, labels: torch.Tensor) -> int:
        """Compose ``N`` digit labels (LSB first) into an integer."""
        return int(sum(int(labels[p]) * (10**p) for p in range(self.N)))

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, dict]:
        idxs = self.groups[index]
        images = torch.stack([self.mnist[int(i)][0].squeeze(0) for i in idxs], dim=0)
        digit_labels = torch.tensor([self.mnist[int(i)][1] for i in idxs], dtype=torch.long)

        a = self._number(digit_labels[: self.N])
        b = self._number(digit_labels[self.N :])
        y_digits = torch.tensor(number_to_digits(a + b, self.N + 1), dtype=torch.long)
        target = {"y_digits": y_digits, "digit_labels": digit_labels}
        return images, target


def get_datasets(
    N: int, root: str = DEFAULT_ROOT, seed: int = 0
) -> Tuple[MNISTAddDataset, MNISTAddDataset]:
    """Return ``(train, test)`` MNISTAdd datasets."""
    return (
        MNISTAddDataset(N, train=True, root=root, seed=seed),
        MNISTAddDataset(N, train=False, root=root, seed=seed),
    )


if __name__ == "__main__":
    os.makedirs(DEFAULT_ROOT, exist_ok=True)
    ds = MNISTAddDataset(N=2, train=True)
    imgs, tgt = ds[0]
    print("num examples:", len(ds), "images:", tuple(imgs.shape))
    print("digit_labels:", tgt["digit_labels"].tolist())
    print("y_digits:", tgt["y_digits"].tolist())
