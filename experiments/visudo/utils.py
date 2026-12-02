import os

import numpy as np

from .programs import cell_to_rowcol, cell_to_varname, varname_to_cell


def render_sudoku_sample(N: int, sampled_indices: dict[str, int]) -> str:
    """Render a sudoku sample as a string.

    Args:
        N: size of the sudoku board (N x N)
        sampled_indices: a dict mapping variable names to their sampled values.
    """
    board = np.zeros((N, N), dtype=int)
    for varname, value in sampled_indices.items():
        cell = varname_to_cell(varname)
        row, col = cell_to_rowcol(cell, N)
        board[row, col] = value
    return "\n".join([" ".join(map(str, row)) for row in board])


def random_grid(N: int) -> dict[str, int]:
    """Generate a random sudoku grid as a dict mapping variable names to their sampled values.

    Args:
        N: size of the sudoku board (4, 6, or 9)
    """

    return {cell_to_varname(idx): int(np.random.randint(0, N)) for idx in range(N**2)}


def sample_non_models(N: int, k: int = 1000, constraint_checker=None) -> list[dict[str, int]]:
    """Sample random worlds that violate at least one Sudoku constraint.

    Args:
        N: board size (e.g. 4, 6, or 9).
        k: number of non-models to collect.
        constraint_checker: callable (assignment, N) -> int returning the number
            of violated constraints.  Defaults to
            ``count_violated_constraints``.

    Returns:
        List of *k* variable-name dicts that are **not** valid Sudoku solutions.
    """
    if constraint_checker is None:
        from .programs import count_violated_constraints

        constraint_checker = count_violated_constraints

    non_models: list[dict[str, int]] = []
    while len(non_models) < k:
        grid = random_grid(N)
        if constraint_checker(grid, N) > 0:
            non_models.append(grid)
    return non_models


def load_known_models(known_models_dir: str, N: int) -> list[dict[str, int]]:
    """Load sudoku solution grids from text files and return them as variable-name dicts.

    Args:
        known_models_dir: path to directory containing ``grids_NxN/`` subdirectories.
        N: board size (e.g. 6 for 6x6 sudoku).

    Returns:
        List of dicts mapping variable names (e.g. "i0") to 0-indexed values.
    """
    grids_dir = os.path.join(known_models_dir, f"grids_{N}x{N}")
    models = []
    for filename in sorted(os.listdir(grids_dir), key=lambda f: int(os.path.splitext(f)[0])):
        if not filename.endswith(".txt"):
            continue
        filepath = os.path.join(grids_dir, filename)
        model: dict[str, int] = {}
        with open(filepath) as f:
            for row_idx, line in enumerate(f):
                for col_idx, val in enumerate(line.split()):
                    cell = row_idx * N + col_idx
                    model[cell_to_varname(cell)] = int(val) - 1  # convert to 0-indexed
        models.append(model)
    return models
