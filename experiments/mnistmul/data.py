"""MNISTMul dataset, built the same way the classic MNISTAdd dataset is.

Inspired by deepproblog's ``deepproblog/examples/MNIST/data/__init__.py``: the MNIST
images are shuffled once (deterministically) and consumed sequentially, ``2N`` at a
time, to form one example. The first ``N`` images spell the first number and the next
``N`` the second, each **least-significant digit first** (so image ``p`` of a number is
its ``A_p`` / coefficient of ``10^p``, matching ``experiments/mnistmul/programs.py``).

Each item yields:
* ``images``: ``(2N, 28, 28)`` float tensor (the ``2N`` MNIST digit images).
* ``target``: dict with
    - ``product``: scalar long, ``A * B``;
    - ``y_digits``: ``(2N,)`` long, product digits ``Y_0..Y_{2N-1}`` (LSB first);
    - ``digit_labels``: ``(2N,)`` long, true labels of the input images ordered
      ``A_0..A_{N-1}, B_0..B_{N-1}`` (LSB first), for digit-accuracy metrics.
"""

from __future__ import annotations

import os
from typing import Tuple

import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from experiments.mnistmul.programs import number_to_digits

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
DEFAULT_ROOT = "data/mnist"


def _load_mnist(root: str, train: bool) -> datasets.MNIST:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]
    )
    return datasets.MNIST(root=root, train=train, download=True, transform=transform)


def _example_groupings(num_images: int, images_per_example: int, seed: int) -> torch.Tensor:
    """Deterministic (seeded) permutation of image indices, chunked into examples.

    Returns a ``(num_examples, images_per_example)`` long tensor of MNIST indices.
    """
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(num_images, generator=g)
    num_examples = num_images // images_per_example
    perm = perm[: num_examples * images_per_example]
    return perm.reshape(num_examples, images_per_example)


class MNISTMulDataset(Dataset):
    """Two ``N``-digit numbers built from MNIST images; the label is their product."""

    def __init__(
        self,
        N: int,
        train: bool,
        root: str = DEFAULT_ROOT,
        seed: int = 0,
    ):
        super().__init__()
        self.N = N
        self.mnist = _load_mnist(root, train)
        # Distinct group orderings for train/test so they never share MNIST digits' pairing.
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
        product = a * b
        y_digits = torch.tensor(
            number_to_digits(product, 2 * self.N), dtype=torch.long
        )
        target = {
            "product": torch.tensor(product, dtype=torch.long),
            "y_digits": y_digits,
            "digit_labels": digit_labels,
        }
        return images, target


def get_datasets(
    N: int, root: str = DEFAULT_ROOT, seed: int = 0
) -> Tuple[MNISTMulDataset, MNISTMulDataset]:
    """Return ``(train, test)`` MNISTMul datasets."""
    train = MNISTMulDataset(N, train=True, root=root, seed=seed)
    test = MNISTMulDataset(N, train=False, root=root, seed=seed)
    return train, test


if __name__ == "__main__":
    # Smoke check: download (if needed) and print one example.
    os.makedirs(DEFAULT_ROOT, exist_ok=True)
    ds = MNISTMulDataset(N=2, train=True)
    imgs, tgt = ds[0]
    print("num examples:", len(ds), "images:", tuple(imgs.shape))
    print("digit_labels:", tgt["digit_labels"].tolist())
    print("product:", int(tgt["product"]), "y_digits:", tgt["y_digits"].tolist())
