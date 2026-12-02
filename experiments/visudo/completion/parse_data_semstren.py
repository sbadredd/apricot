from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import TensorDataset


def process_inputs(
    X: torch.Tensor, Ximg: torch.Tensor, Y: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Process input tensors for Sudoku dataset.

    Args:
        X: Input puzzle, shape [N, 9, 9, 9] - one-hot encoded puzzle with some cells zeroed out
        Ximg: Image features, shape [N, 9, 9, 1, 28, 28] - one 28x28 image per cell
        Y: Ground truth solution, shape [N, 9, 9, 9] - one-hot encoded complete solution

    Returns:
        Tuple of (X, Ximg, Y, is_input):
        - X: Flattened input puzzle, shape [N, 729] (9*9*9 = 729)
             One-hot encoded values for each cell position (729 = 9 rows * 9 cols * 9 possible values)
        - Ximg: Flattened image features, shape [N, 81, 1, 28, 28] (81 = 9*9 cells)
                One 28x28 grayscale image per cell in the 9x9 grid
        - Y: Flattened ground truth solution, shape [N, 729]
             One-hot encoded complete solution, same format as X
        - is_input: Binary mask, shape [N, 729]
                    Indicates which cells are given (non-zero) in the input puzzle X
                    Value 1 means the cell has a value, 0 means it's empty (to be predicted)
    """
    # Create binary mask: 1 if cell has any value, 0 if empty
    is_input = X.sum(dim=3, keepdim=True).expand_as(X).int().sign()

    # Flatten image features: [N, 9, 9, 1, 28, 28] -> [N, 81, 1, 28, 28]
    Ximg = Ximg.flatten(start_dim=1, end_dim=2)
    Ximg = Ximg.unsqueeze(2).float()

    # Flatten all tensors: [N, 9, 9, 9] -> [N, 729]
    X = X.view(X.size(0), -1)
    Y = Y.view(Y.size(0), -1)
    is_input = is_input.view(is_input.size(0), -1)

    return X, Ximg, Y, is_input


def load_data(
    data_dir: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load data files from the specified directory."""
    data_path = Path(data_dir)
    with open(data_path / "features.pt", "rb") as f:
        X_in = torch.load(f)
    with open(data_path / "features_img.pt", "rb") as f:
        Ximg_in = torch.load(f)
    with open(data_path / "labels.pt", "rb") as f:
        Y_in = torch.load(f)
    with open(data_path / "perm.pt", "rb") as f:
        perm = torch.load(f)
    return X_in, Ximg_in, Y_in, perm


def prepare_inputs(Y: torch.Tensor, num_samples: int = 10000) -> torch.Tensor:
    """Prepare input puzzle X_in from complete solution Y by randomly zeroing out 17 cells.

    This creates a partially filled puzzle from the complete solution by randomly
    removing 17 cell values (setting them to all zeros in the one-hot encoding).

    Args:
        Y: Complete solution, shape [N, 9, 9, 9] (one-hot encoded)
        num_samples: Number of samples (default: 10000)

    Returns:
        X_in: Partially filled puzzle, shape [N, 9, 9, 9]
    """
    X_in = Y.clone().detach()
    X_in = X_in.view(-1, 81, 9)
    tmp = torch.randint(0, 81, (Y.shape[0], 17))
    X_in[torch.arange(num_samples).unsqueeze(1), tmp] = torch.tensor([0.0] * 9)
    X_in = X_in.view(-1, 9, 9, 9)
    return X_in


def create_datasets(
    data_dir: str, train_split: float = 0.9
) -> Tuple[TensorDataset, TensorDataset]:
    """Create train and test datasets from data files.

    The datasets contain:
    - X: Input puzzle (partially filled, some cells zeroed out), shape [N, 729]
    - is_input: Binary mask indicating which cells are given, shape [N, 729].
    - Y: Ground truth complete solution, shape [N, 729]

    Args:
        data_dir: Path to directory containing data files
        train_split: Fraction of data to use for training (default: 0.9)

    Returns:
        Tuple of (train_dataset, test_dataset)
        Each dataset returns (X, is_input, Y) when indexed
    """
    X_in, Ximg_in, Y_in, perm = load_data(data_dir)
    X_in = prepare_inputs(Y_in, num_samples=Y_in.shape[0])

    X, Ximg, Y, is_input = process_inputs(X_in, Ximg_in, Y_in)

    N = X_in.size(0)
    nTrain = int(N * train_split)

    sudoku_train = TensorDataset(X[:nTrain], is_input[:nTrain], Y[:nTrain])
    sudoku_test = TensorDataset(X[nTrain:], is_input[nTrain:], Y[nTrain:])

    return sudoku_train, sudoku_test


def show_sudoku(one_hot: torch.Tensor) -> torch.Tensor:
    """Convert one-hot encoded Sudoku puzzle to human-readable format.

    Converts a one-hot encoded puzzle (shape [..., 9, 9, 9]) to a 2D grid
    (shape [..., 9, 9]) where each cell contains:
    - A digit 1-9 if the cell is filled
    - 0 if the cell is empty

    Args:
        one_hot: One-hot encoded puzzle, shape [..., 9, 9, 9]
             Last dimension is one-hot encoding (9 possible values)

    Returns:
        Human-readable puzzle, shape [..., 9, 9]
        - Values 1-9 represent filled cells
        - Value 0 represents empty cells
    """
    # argmax finds the digit (0-8), +1 converts to 1-9
    # sum(-1) creates a mask: 1 if cell has value, 0 if empty
    # multiplication zeros out empty cells
    return (torch.argmax(one_hot, -1) + 1) * (one_hot.sum(-1).long())


if __name__ == "__main__":
    train, test = create_datasets("data/sudoku")
    print(train[0])
    print(test[0])
