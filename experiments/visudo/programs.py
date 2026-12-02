import torch
from symtt.symbolic import SymTensor

from apricot.programs import CallableProgram, ConjunctionProgram


def rowcol_to_cell(row: int, col: int, N: int = 9) -> int:
    """Returns the index of a cell in a sudoku grid"""
    return row * N + col


def cell_to_rowcol(cell: int, N: int = 9) -> tuple[int, int]:
    """Returns the row and column of a cell in a sudoku grid"""
    return cell // N, cell % N


def row_constraints(N: int = 9) -> list[tuple[int, int]]:
    """
    Returns list of (i, j) pairs of cells in rows of a sudoku grid that should be pairwise distinct,
    for a board of size N x N.
    """
    constraints = []
    for row in range(N):
        for col1 in range(N):
            for col2 in range(col1 + 1, N):
                constraints.append((rowcol_to_cell(row, col1, N), rowcol_to_cell(row, col2, N)))
    return constraints


def column_constraints(N: int = 9) -> list[tuple[int, int]]:
    """
    Returns list of (i, j) pairs of cells in columns of a sudoku grid that should be pairwise distinct,
    for a board of size N x N.
    """
    constraints = []
    for col in range(N):
        for row1 in range(N):
            for row2 in range(row1 + 1, N):
                constraints.append((rowcol_to_cell(row1, col, N), rowcol_to_cell(row2, col, N)))
    return constraints


def box_constraints(
    N: int = 9,
    block_rows: int = 3,
    block_cols: int = 3,
    exclude_row_col_pairs: bool = False,
) -> list[tuple[int, int]]:
    """
    Returns list of (i, j) pairs of cells in boxes of a sudoku grid that should be pairwise distinct.

    Args:
        N: Size of the sudoku grid (default 6)
        block_rows: Height of the block (default 2)
        block_cols: Width of the block (default 3)
        exclude_row_col_pairs: If True, excludes pairs that are already covered by row or column constraints
    """
    # Verify dimensions match
    if block_rows * block_cols != N:
        raise ValueError(f"Block dimensions {block_rows}x{block_cols} do not match Grid size {N}")

    # Calculate number of blocks along vertical and horizontal axes
    num_blocks_vertical = N // block_rows
    num_blocks_horizontal = N // block_cols

    constraints = []

    # Iterate through each block
    for b_row in range(num_blocks_vertical):
        for b_col in range(num_blocks_horizontal):
            # Get all cells in this specific block
            cells_in_box = []

            # Calculate range for current block
            row_start = b_row * block_rows
            row_end = (b_row + 1) * block_rows
            col_start = b_col * block_cols
            col_end = (b_col + 1) * block_cols

            for r in range(row_start, row_end):
                for c in range(col_start, col_end):
                    cells_in_box.append(rowcol_to_cell(r, c, N))

            # Generate all pairs within this box
            for i in range(len(cells_in_box)):
                for j in range(i + 1, len(cells_in_box)):
                    cell_i = cells_in_box[i]
                    cell_j = cells_in_box[j]
                    if exclude_row_col_pairs:
                        # Convert cell indices back to row/col coordinates
                        row_i, col_i = cell_to_rowcol(cell_i, N)
                        row_j, col_j = cell_to_rowcol(cell_j, N)
                        # Skip if cells are in the same row or same column
                        if row_i == row_j or col_i == col_j:
                            continue
                    constraints.append((cell_i, cell_j))
    return constraints


def all_constraints(N: int = 9, block_rows: int = 3, block_cols: int = 3) -> list[tuple[int, int]]:
    """
    Returns list of (i, j) pairs of cells in a sudoku grid that should be pairwise distinct,
    for a board of size N x N.
    """
    return (
        row_constraints(N)
        + column_constraints(N)
        + box_constraints(N, block_rows, block_cols, exclude_row_col_pairs=True)
    )


def program_summary_distinct_pair(N: int = 9) -> torch.Tensor:
    """
    Returns the tensor summary of the pairwise distinct program for a sudoku board of size N x N.
    The tensor has size (N, N) with 1 everywhere except on the diagonal.
    That is, TS[i, j] = i != j for all i, j.
    """
    return (torch.ones(N, N) - torch.eye(N)).bool()


def get_constraints_factors(N: int = 9) -> list[SymTensor]:
    """
    Returns a list of tensor factors for the constraints of a sudoku board of size N x N.
    """
    if N == 4:
        block_rows, block_cols = 2, 2
    elif N == 9:
        block_rows, block_cols = 3, 3
    elif N == 6:
        block_rows, block_cols = 2, 3
    else:
        raise ValueError(f"Unsupported board size N={N}")
    return [
        SymTensor(
            program_summary_distinct_pair(N),
            [cell_to_varname(i), cell_to_varname(j)])
        for i, j in all_constraints(N, block_rows, block_cols)
    ]


def cell_to_varname(cell: int) -> str:
    """Returns a symbolic name for a cell in a sudoku board"""
    return f"i{cell}"


def varname_to_cell(varname: str) -> int:
    """Returns the cell index from a symbolic name for a cell in a sudoku board"""
    return int(varname.split("i")[1])


def count_violated_constraints(assignment: dict[str, int], N: int = 9) -> int:
    """
    Evaluates whether a given assignment of values to cells satisfies the constraints of a sudoku board.

    Args:
        assignment: A dictionary mapping variable names (e.g. "i0", "i1", ...) to their assigned values (0 to N-1)
        constraints: A list of pairs of cell indices that should be distinct

    Returns:
        The number of constraints that are violated.
    """
    count = 0
    if N == 4:
        constraints = all_constraints(N, block_rows=2, block_cols=2)
    elif N == 6:
        constraints = all_constraints(N, block_rows=2, block_cols=3)
    elif N == 9:
        constraints = all_constraints(N, block_rows=3, block_cols=3)
    else:
        raise ValueError(f"Unsupported board size N={N}")
    for cell_i, cell_j in constraints:
        var_i = cell_to_varname(cell_i)
        var_j = cell_to_varname(cell_j)
        if assignment[var_i] == assignment[var_j]:
            count += 1
    return count


class DistinctPairProgram(CallableProgram):
    """Program that checks whether two named variables have distinct values."""

    def __init__(self, var1: str, var2: str):
        self.var1 = var1
        self.var2 = var2

    def __call__(self, assignment: dict[str, int]) -> bool:
        return assignment[self.var1] != assignment[self.var2]


def program_to_dimacs(program: CallableProgram, N: int) -> tuple[str, dict[str, list[int]]]:
    """Convert a (conjunction of) DistinctPair program into a DIMACS CNF string.

    Returns the DIMACS text and a mapping from each original variable name to
    the N SAT variable ids (1-indexed) encoding its N possible values.
    """
    var_names: list[str] = []
    seen: set[str] = set()
    pairs: list[tuple[str, str]] = []

    def walk(p: CallableProgram) -> None:
        if isinstance(p, ConjunctionProgram):
            walk(p.left)
            walk(p.right)
        elif isinstance(p, DistinctPairProgram):
            for v in (p.var1, p.var2):
                if v not in seen:
                    seen.add(v)
                    var_names.append(v)
            pairs.append((p.var1, p.var2))
        else:
            raise ValueError(f"Unsupported program type: {type(p).__name__}")

    walk(program)

    mapping: dict[str, list[int]] = {}
    next_id = 1
    for name in var_names:
        mapping[name] = list(range(next_id, next_id + N))
        next_id += N
    num_vars = next_id - 1

    clauses: list[list[int]] = []

    # Categorical constraints: exactly-one value per original variable.
    for name in var_names:
        lits = mapping[name]
        clauses.append(list(lits))  # at-least-one
        for a in range(N):
            for b in range(a + 1, N):
                clauses.append([-lits[a], -lits[b]])  # at-most-one

    # Distinct-pair constraints: the two variables cannot share the same value.
    for v1, v2 in pairs:
        l1, l2 = mapping[v1], mapping[v2]
        for d in range(N):
            clauses.append([-l1[d], -l2[d]])

    lines = [f"p cnf {num_vars} {len(clauses)}"]
    lines.extend(" ".join(str(x) for x in c) + " 0" for c in clauses)
    return "\n".join(lines) + "\n", mapping
