#!/usr/bin/env bash
# Job file for the Sudoku compilation ablation (paper Sec. 5.1, Fig. 3 / Fig. 8, Table 1).
# Each APRICOT run writes a per-round tracker (log-MC, time, #factors) that
# experiments/visudo/plot_pareto.py turns into the Pareto fronts.
# Usage: bash scripts/make_sudoku_jobs.sh > scripts/jobs/sudoku_mc.txt
set -euo pipefail
for N in 4 6 9; do
  # SDD baselines: exact compilation, and the SDD pipeline (exact apply rounds + independence)
  echo "uv run python -m experiments.visudo.mc_sdd N=$N"
  echo "uv run python -m experiments.visudo.mc_sddaco N=$N"
  for op in httround hatt tci rsi; do
    ntries=$([[ "$op" == "tci" || "$op" == "httround" ]] && echo 1 || echo 3)
    for rmax in 500; do
      for rmax_init in 10 30 500; do
        for max_size in 0 1e6 1e9; do
          # without dense pre-multiplication only the smallest initial rank is run
          if [[ "$max_size" == "0" && "$rmax_init" != "10" ]]; then continue; fi
          echo "uv run python -m experiments.visudo.mc_apricot N=$N seed=0 device=__GPU__" \
            "apricot/ops@product_apricot.op_config=$op" \
            "product_apricot.product_apricot.rmax=$rmax" \
            "product_apricot.product_apricot.rmax_init=$rmax_init" \
            "product_apricot.partitioning.max_size=$max_size" \
            "product_apricot.tree_mult.ntries=$ntries"
        done
      done
    done
  done
done
