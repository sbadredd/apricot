# APRICOT

Code for **Where to Approximate in Neurosymbolic Inference?** (NeurIPS 2026) —
[paper](https://arxiv.org/abs/2611.13862) ·
[blog post](https://sbadredd.github.io/blog/2026/where-to-approximate/) ·
[poster](https://neurips.cc/virtual/2026/loc/paris/poster/153022).

APRICOT (*APproximate Representations for Inference and COmpilation using Tensor trains*)
compiles a neurosymbolic program bottom-up into tensor trains:

1. **Factor compilation** — each constraint is a dense tensor, optionally pre-multiplied
   with its neighbours (hypergraph partitioning with KaHyPar), then decomposed with TT-SVD
   at rank `R_init`.
2. **Multiplication** `M → K` — factors are multiplied pairwise, exactly while the ranks fit,
   then with a *recompressed* product capped at rank `R`: TT-Round, HaTT, TCI or RSI.
3. **Reduction** `K → 1` — the remaining `K` factors are combined either by an exact final
   contraction (`K ≤ 2`) or by the independence (fuzzy) reduction.

The tensor-train layer (symbolic broadcasting, recompressed Hadamard products) lives in its
own library, [`symtt`](https://github.com/sbadredd/symtt). This repository holds the
compilation pipeline, the baselines and the experiments of the paper.

> This is research code, released to reproduce the paper. It is not maintained as a
> library; for reusable tensor-train code, use `symtt`.

## Install

```bash
git clone https://github.com/sbadredd/apricot.git && cd apricot
uv sync              # Python 3.9+, installs symtt, PyTorch, PySDD, KLay, KaHyPar, Hydra
uv run pytest        # ~1 min on CPU
```

Experiments log to stdout and JSON; pass `use_wandb=true` (Hydra scripts) to also log to
Weights & Biases.

## Repository layout

| Path | Contents |
| --- | --- |
| `apricot/pipeline.py` | `ProductPipeline`: partitioning → TT-SVD → multiplication, from a Hydra config. |
| `apricot/mult.py` | `ProductAPRICOT` (the compiled object, with MC/WMC queries) and `TreeMultiplier` (multiplication schedule: matchmaking, exact-vs-recompressed rounds, `reduce_to`). |
| `apricot/ve.py` | Variable-elimination and ordered contraction schedules (sum out auxiliary variables as soon as they close). |
| `apricot/partitioning.py`, `apricot/ordering/` | Dense pre-multiplication groups (KaHyPar) and the global variable ordering (spectral seriation). |
| `apricot/fuzzy.py`, `apricot/wmc.py` | Independence reduction and (weighted) model counting over TT factors. |
| `apricot/mult_recorder.py` | Per-round trackers (fuzzy MC estimate, AP on known models/non-models, time, #factors) used for the Pareto plots. |
| `apricot/programs.py` | `CallableProgram`: a constraint as a Python predicate, used by the experiments to build the factors' truth tables. |
| `apricot/configs/`, `confs/` | Dataclass configs and the Hydra YAMLs (`confs/apricot/` holds the pipeline and the recompression operators). |
| `baselines/sdd/` | CNF parsing, SDD compilation and evaluation with PySDD. |
| `baselines/sddaco/` | SDD pipeline: exact SDD apply rounds down to `K` factors, then independence reduction. |
| `experiments/` | One folder per task; each has its own README with design notes. |
| `scripts/` | Job files for every paper run and the GPU work queue that ran them. |

Method names in the code: **apricot** (this paper), **sddaco** (SDD baselines — with
`reduce_to=1` it is exact compilation, the Semantic Loss / DeepProbLog setting), **fuzzy**
(independence reduction, the LTN / DFL setting).

### Pipeline knobs

All APRICOT scripts share `confs/apricot/product_apricot.yaml`; override from the command
line with Hydra, e.g. `product_apricot.product_apricot.rmax=500`.

| Paper | Config key |
| --- | --- |
| dense pre-multiplication budget `B` | `product_apricot.partitioning.max_size` (`-1`/`0` = off, `1e6`, `1e9`) |
| initial rank `R_init` | `product_apricot.product_apricot.rmax_init` |
| max rank `R` | `product_apricot.product_apricot.rmax` |
| reduction target `K` | `product_apricot.product_apricot.reduce_to` |
| recompression strategy | `apricot/ops@product_apricot.op_config=` `httround` (TT-Round), `hatt`, `tci`, `rsi` |
| multiplication schedule | `product_apricot.tree_mult.matchmaking` (`shared_vars` = dependency-first, `random`); `contraction=ve` for variable elimination |

## Data

| Task | Where it goes | How to get it |
| --- | --- | --- |
| MNISTAdd, MNISTMul | `data/mnist/` | Downloaded automatically by torchvision on first run. |
| Sudoku model counting | `data/sudoku/sudoku_{4,6,9}.cnf`, `data/sudoku_models/` | Included. |
| ViSudo-Classification | `data/ViSudo-PC/` | See below. |
| ViSudo-Completion | `data/sudoku/{features,features_img,labels,perm}.pt` | See below. |
| CLEVR-Diff / CountDiff | `data/clevr_hans/CLEVR-Hans3/{train,test}/` | Download CLEVR-Hans3 from [ml-research/CLEVR-Hans](https://github.com/ml-research/CLEVR-Hans) and extract it there. Object crops are cached on first use. |

ViSudo-PC (Augustine et al.):

```bash
mkdir -p data/ViSudo-PC
uvx gdown 'https://drive.google.com/uc?id=129rL0H_3RCB_f39YU8BM5vGt0Gh5_G4F' -O data/ViSudo-PC/ViSudo-PC_9.zip
unzip data/ViSudo-PC/ViSudo-PC_9.zip -d data/ViSudo-PC && rm data/ViSudo-PC/ViSudo-PC_9.zip
```

Visual Sudoku completion (SATNet data):

```bash
wget https://powei.tw/sudoku.zip && unzip sudoku.zip -d data/ && rm sudoku.zip   # -> data/sudoku/*.pt
```

## Reproducing the paper

Every multi-seed result was produced by running a job file through `scripts/queue.sh`, a
lock-based queue that keeps one job per GPU, replaces `__GPU__` by `cuda:N`, and kills
jobs that exceed a wall-clock cap (6 h in the paper):

```bash
bash scripts/queue.sh scripts/jobs/<task>.txt logs/<task> 21600 4   # 4 GPUs
```

Seeds control compilation and network initialisation, never the data. Runs that exceed
the budget are reported as OOM / timeout. The single commands below are representative
lines from those files.

### §5.1 Sudoku compilation ablation (Fig. 3, Fig. 8, Table 1)

```bash
bash scripts/make_sudoku_jobs.sh > scripts/jobs/sudoku_mc.txt     # N ∈ {4,6,9} × strategy × R_init × B
bash scripts/queue.sh scripts/jobs/sudoku_mc.txt logs/sudoku_mc 7200 4

# one run: 9x9, TT-Round, B = 1e6, R_init = 30, R = 500
uv run python -m experiments.visudo.mc_apricot N=9 device=cuda:0 \
    apricot/ops@product_apricot.op_config=httround product_apricot.partitioning.max_size=1e6 \
    product_apricot.product_apricot.rmax_init=30 product_apricot.product_apricot.rmax=500
uv run python -m experiments.visudo.mc_sdd    N=4   # exact SDD
uv run python -m experiments.visudo.mc_sddaco N=4   # SDD pipeline

# Pareto fronts from the per-round trackers in mult_trackers/ and sddaco_trackers/
uv run python experiments/visudo/plot_pareto.py --N 4      # also --N 6
uv run python experiments/visudo/plot_pareto_9.py --N 9
```

Each run records every multiplication round, so a single run gives the points for all
reduction targets `K`.

### §5.2 Weighted inference (Fig. 4)

64 shared Dirichlet(1) weightings; error is the median `|log10(WMC_hat / WMC)|`
(protocol in `experiments/utils/wmc_bench.py`).

```bash
uv run python -m experiments.mnistadd.bench_compile --N 1 10 100 --device cuda:0
uv run python -m experiments.mnistmul.eval_mc --N 3 --program latent --method apricot \
    --device cuda:0 --reduce_to 2 --rmax 1200 --eager --contraction ve --nsamples 512
uv run python -m experiments.clevr.bench_compile --program diff --attrs 24 \
    --m 2 4 8 16 --rmax 256 --device cuda:0 --sdd-mem-gib 64
uv run python -m experiments.clevr.bench_compile --program countdiff --attrs 12 \
    --m 2 4 8 16 --rmax 512 --device cuda:0 --sdd-mem-gib 64
```

The SDD rows run in a child process capped at `--sdd-mem-gib` (Linux only; uncapped on macOS).

### §5.3 Learning (Fig. 5)

| Task | Job file | Settings (App. H.5) |
| --- | --- | --- |
| MNISTAdd, `L ∈ {1, 10, 100}` | `scripts/jobs/mnistadd.txt` | 30 epochs, lr 1e-3, batch 32 (8 at `L=100`) |
| MNISTMul, `L ∈ {1, 2, 3}` | `scripts/jobs/mnistmul.txt` | 10 epochs, lr 1e-3, batch 32, `R=1200` |
| CLEVR-Diff / CountDiff | `scripts/jobs/clevr.txt` | 40 epochs, lr 1e-3, batch 32 |
| ViSudo-Completion | `scripts/jobs/visudo_completion.txt` | 20 epochs, lr 1e-5, batch 8 |
| ViSudo-Classification | defaults of `confs/visudo_classification*.yaml` | 2000 epochs, lr 1e-3, batch 20 |

```bash
# MNISTAdd (apricot / sddaco / fuzzy)
uv run python -m experiments.mnistadd.main_apricot N=100 epochs=30 lr=1e-3 batch_size=8 \
    eliminate_carries=true device=cuda:0 seed=0 reseed_after_compile=false apricot_cache_dir=null
uv run python -m experiments.mnistadd.main_sddaco  N=10 epochs=30 lr=1e-3 device=cuda:0 seed=0
uv run python -m experiments.mnistadd.main_fuzzy   N=1  epochs=30 lr=1e-3 device=cuda:0 seed=0

# MNISTMul: apricot and SDD use the `latent` program; fuzzy needs `carry`
uv run python -m experiments.mnistmul.main_apricot N=3 program=latent epochs=10 lr=1e-3 device=cuda:0 \
    seed=0 apricot_cache_dir=null +reseed_after_compile=false \
    product_apricot.product_apricot.rmax_init=700 product_apricot.product_apricot.rmax=1200 \
    product_apricot.product_apricot.reduce_to=2 +eager_elimination=true +contraction=ve +scheduler=cosine
uv run python -m experiments.mnistmul.main_sddaco N=2 program=latent epochs=10 lr=1e-3 device=cuda:0 seed=0
uv run python -m experiments.mnistmul.main_fuzzy  N=2 program=carry  epochs=10 lr=1e-3 device=cuda:0 seed=0

# CLEVR: one encoder per (method, m); --method ∈ {apricot, sdd, fuzzy, supervised}
uv run python -m experiments.clevr.train_resampled --method apricot --rmax 512 \
    --program countdiff --key-dist natural --m 16 --seed 0 --n-train 10000 --n-test 2000 \
    --epochs 40 --batch-size 32 --lr 1e-3 --data-seed 0 --device cuda:0 --out clevr_resampled_runs/countdiff_m16_apricot_s0.json
uv run python -m experiments.clevr.train_resampled --method apricot --rmax 256 \
    --program diff --key-attrs shape,colour --m 8 --seed 0 --n-train 10000 --n-test 2000 \
    --epochs 40 --batch-size 32 --lr 1e-3 --data-seed 0 --device cuda:0 --out clevr_resampled_runs/diff_m8_apricot_s0.json

# Visual Sudoku (9x9): B = 1e6, R_init = 30, R = 500
uv run python -m experiments.visudo.classification.main_apricot device=cuda:0 seed=0
uv run python -m experiments.visudo.classification.main_sddaco  device=cuda:0 seed=0
uv run python -m experiments.visudo.classification.main_fuzzy   device=cuda:0 seed=0
uv run python -m experiments.visudo.completion.main_apricot device=cuda:0 seed=0 lr=1e-5 \
    product_apricot.partitioning.max_size=1e6 product_apricot.product_apricot.rmax_init=30 \
    product_apricot.product_apricot.rmax=500 product_apricot.product_apricot.reduce_to=26 apricot_cache_dir=null
uv run python -m experiments.visudo.completion.main_sddaco device=cuda:0 seed=0
uv run python -m experiments.visudo.completion.main_fuzzy  device=cuda:0 seed=0
```

Collecting results: MNIST runs write `training_results.json` under `<task>_<method>_results/`;
`uv run python -m experiments.utils.collect_seed_queue logs/<task>` joins a queue's
`progress.log` with those files and prints mean ± std per cell. CLEVR runs write one JSON
per run to `--out` (`concept_acc`, `output_acc`, `balanced_output_acc`, `readout_acc`).

Practical notes:

* `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (set by the queue) is needed for the
  largest cells.
* KLay writes a temporary `tmp.sdd` in the working directory: do not run two MNIST SDD
  jobs concurrently from the same directory.
* `apricot_cache_dir=null` forces a fresh compilation per seed; set a directory to reuse
  compiled circuits across runs.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{badreddine2026where,
  title     = {Where to Approximate in Neurosymbolic Inference?},
  author    = {Badreddine, Samy and van Krieken, Emile and Serafini, Luciano and Vergari, Antonio},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  eprint    = {2611.13862},
  archivePrefix = {arXiv}
}
```

## License

MIT, see [LICENSE](LICENSE).
