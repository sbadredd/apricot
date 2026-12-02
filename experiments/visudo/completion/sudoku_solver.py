"""Backtracking 9x9 Sudoku solver.

Used by the completion experiments to check whether a set of "given" cells
(predicted greedily from the model) uniquely determines a board that matches
the ground-truth solution.

The board representation is a 9x9 list of lists of ints where ``0`` marks an
empty cell and ``1..9`` mark filled cells. ``solve_sudoku`` returns a solved
board or ``None`` if the givens admit no valid completion. ``givens_consistent``
checks whether the givens themselves already violate a row/column/box
constraint (in which case no solver call is needed).
"""

from __future__ import annotations


def givens_consistent(grid: list[list[int]]) -> bool:
    """Return True iff no row, column, or 3x3 box contains a duplicate digit
    among the filled cells of ``grid``."""
    for r in range(9):
        seen = set()
        for c in range(9):
            v = grid[r][c]
            if v == 0:
                continue
            if v in seen:
                return False
            seen.add(v)
    for c in range(9):
        seen = set()
        for r in range(9):
            v = grid[r][c]
            if v == 0:
                continue
            if v in seen:
                return False
            seen.add(v)
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            seen = set()
            for r in range(br, br + 3):
                for c in range(bc, bc + 3):
                    v = grid[r][c]
                    if v == 0:
                        continue
                    if v in seen:
                        return False
                    seen.add(v)
    return True


def solve_sudoku(grid: list[list[int]]) -> list[list[int]] | None:
    """Solve a 9x9 Sudoku by backtracking.

    ``grid`` is a 9x9 list of lists with ``0`` for empty cells and ``1..9`` for
    givens. Returns a new 9x9 grid filled with the first solution found, or
    ``None`` if no solution exists.

    Note: this returns the *first* solution. If the givens under-constrain the
    board, multiple completions may exist and only one is returned.
    """
    work = [row[:] for row in grid]

    def valid(r: int, c: int, v: int) -> bool:
        for j in range(9):
            if work[r][j] == v:
                return False
        for i in range(9):
            if work[i][c] == v:
                return False
        br, bc = 3 * (r // 3), 3 * (c // 3)
        for i in range(br, br + 3):
            for j in range(bc, bc + 3):
                if work[i][j] == v:
                    return False
        return True

    def recurse() -> bool:
        for r in range(9):
            for c in range(9):
                if work[r][c] == 0:
                    for v in range(1, 10):
                        if valid(r, c, v):
                            work[r][c] = v
                            if recurse():
                                return True
                            work[r][c] = 0
                    return False
        return True

    if not givens_consistent(work):
        return None
    return work if recurse() else None
