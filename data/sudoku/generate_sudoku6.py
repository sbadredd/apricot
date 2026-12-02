def generate_sudoku_cnf_6x6():
    N = 6
    rows = 6
    cols = 6

    # 2x3 blocks means 2 rows high, 3 columns wide
    block_height = 2
    block_width = 3

    clauses = []

    # Helper to get variable number (1-based index)
    # r (0-5), c (0-5), v (1-6)
    def get_var(r, c, v):
        return (r * N * N) + (c * N) + v

    # 1. Cell Definedness: Each cell must have at least one value (1..6)
    for r in range(rows):
        for c in range(cols):
            clause = []
            for v in range(1, N + 1):
                clause.append(get_var(r, c, v))
            clauses.append(clause)

    # 2. Cell Uniqueness: Each cell has at most one value
    for r in range(rows):
        for c in range(cols):
            for v1 in range(1, N + 1):
                for v2 in range(v1 + 1, N + 1):
                    clauses.append([-get_var(r, c, v1), -get_var(r, c, v2)])

    # 3. Row Uniqueness: Each value appears once per row
    for r in range(rows):
        for v in range(1, N + 1):
            for c1 in range(cols):
                for c2 in range(c1 + 1, cols):
                    clauses.append([-get_var(r, c1, v), -get_var(r, c2, v)])

    # 4. Column Uniqueness: Each value appears once per column
    for c in range(cols):
        for v in range(1, N + 1):
            for r1 in range(rows):
                for r2 in range(r1 + 1, rows):
                    clauses.append([-get_var(r1, c, v), -get_var(r2, c, v)])

    # 5. Block Uniqueness: Each value appears once per 2x3 block
    # Iterate over block starting positions
    for br in range(0, rows, block_height):  # 0, 2, 4
        for bc in range(0, cols, block_width):  # 0, 3
            for v in range(1, N + 1):
                # Collect all variables for value v in this block
                block_vars = []
                for i in range(block_height):
                    for j in range(block_width):
                        block_vars.append(get_var(br + i, bc + j, v))

                # Create pairwise exclusions for this block
                for i in range(len(block_vars)):
                    for j in range(i + 1, len(block_vars)):
                        clauses.append([-block_vars[i], -block_vars[j]])

    # Output formatting
    header = f"p cnf {N * N * N} {len(clauses)}"
    print(header)
    for clause in clauses:
        print(" ".join(map(str, clause)) + " 0")


if __name__ == "__main__":
    generate_sudoku_cnf_6x6()
