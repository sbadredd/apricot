import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class DigitConv(nn.Module):
    """
    Convolutional neural network for MNIST digit recognition. From:
    https://github.com/pytorch/examples/blob/master/mnist/main.py
    """

    def __init__(self):
        super(DigitConv, self).__init__()
        self.conv1 = nn.Conv2d(1, 20, 5, 1)
        self.conv2 = nn.Conv2d(20, 50, 5, 1)
        self.fc1 = nn.Linear(4 * 4 * 50, 500)
        self.fc2 = nn.Linear(500, 10)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2, 2)
        x = x.view(-1, 4 * 4 * 50)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class MNISTSudokuSolver(nn.Module):
    def __init__(self, boardSz):
        super(MNISTSudokuSolver, self).__init__()
        self.digit_convnet = DigitConv()
        self.boardSz = boardSz
        self.nSq = boardSz**2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """_summary_

        Args:
            x: (batch_size, 9*9, 1, 28, 28) tensor of MNIST digit images corresponding to the
                cells of the sudoku board. The order of the cells is row-major (i.e. first 9 are
                the first row, next 9 are the second row, etc.)

        Returns:
            logits: (batch_size, 9, 9, 9) tensor of logits for the digit in each cell.
        """
        x = rearrange(x, "b (r c) ... -> (b r c) ...", r=self.boardSz, c=self.boardSz)
        digit_guess = self.digit_convnet(x)
        digit_guess = digit_guess[:, :9].contiguous()
        return rearrange(digit_guess, "(b r c) d -> b r c d", r=self.boardSz, c=self.boardSz)
