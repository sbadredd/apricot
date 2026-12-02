# MNISTAdd — fuzzy vs SDD vs APRICOT

> Design notes for this task. The commands used for the paper are in the top-level
> [README](../../README.md).

Two numbers of `N` MNIST digits each are given as input; the label is their **sum**. An
MNIST network predicts a distribution over each input digit and the rules of column
addition derive a distribution over the `N+1` digits of the sum. The three methods differ
only in **how the carries are marginalized**.

## The program

Variables: input digits `A_i`, `B_i` (`i = 0..N-1`, domain 10), output digits `Y_k`
(`k = 0..N`, domain 10) and carries `C_i` (`i = 0..N-1`, domain **2** — a column is at
most `9 + 9 + 1 = 19`). One clause per output digit, `N+1` in total:

```
A_0 + B_0             = Y_0 + 10 C_0                (no incoming carry)
A_i + B_i + C_{i-1}   = Y_i + 10 C_i     i = 1..N-1
              C_{N-1} = Y_N                         (top digit is the last carry)
```

Unlike MNISTMul there is **nothing to factorize further**: every clause already has scope
`{A_i, B_i, C_{i-1}, Y_i, C_i}`, i.e. a dense table of `10*10*2*10*2 = 4000` entries at any
`N`. So this experiment has a **single program**, no latent variants and no `use_refined`
switch — which is exactly why it isolates the carry-marginalization question.

## Why the variable order is free here (`fixed_var_order`)

The clauses form a **chain**: clause `i` and clause `i+1` share only `C_i`. Laying the
variables out as

```
a0 b0 y0 c0 | a1 b1 y1 c1 | ... | a_{N-1} b_{N-1} y_{N-1} c_{N-1} | y_N
```

makes every clause's scope contiguous (clause `i` spans `c_{i-1} .. c_i`), so
`apricot.ordering.cost_sigma` of this order is **0** — no identity cores are inserted when
broadcasting the factors to a common order. And every cut of the conjunction only has to
carry the value of one carry bit, so the *exact* TT has bond dimension 2 across each block
boundary.

Both compilers are handed this order instead of solving for it:

* APRICOT — `programs.fixed_var_order(N)` goes straight into `ProductAPRICOT` via the new
  `var_order` argument (`ProductPipeline.compile(..., var_order=...)`), bypassing
  `apricot.ordering.solve`. Set `fixed_var_order=false` to fall back to the solver.
* SDD — `cnf.literal_order` builds the vtree from the same order. (In MNISTMul a solved
  order was the difference between a ~20s compile and not finishing in 22 minutes; here
  the answer is known a priori.)

Measured by `python -m experiments.mnistadd.bench_compile --N 1 10 100 --device cpu cuda:0`.
APRICOT is `eliminate_carries` all the way to one factor (`reduce_to=1`) — the configuration
the results below use. Both devices are warmed with a throwaway compile first, since the
first CUDA context and the first `SddManager` each cost seconds regardless of problem size.

The **tag** column reads like the diagrams in `experiments/visudo/plot_pareto_9.py`: the
number of program clauses, the compilation steps, and the resulting factor count. The
script also emits each tag as a LaTeX string (`% LaTeX tag` lines) using the same
`\TTSVD` / `\KC` macros and colours, so they paste straight into that figure's preamble.

The parenthesised numbers are the **ranks actually reached**, not the `rmax_init`/`rmax`
caps. `plot_pareto_9` prints the caps because there they are the swept knobs; here they are
set to 500 and *never bind*, so printing them would imply a rank-500 compilation when the
truth is rank 20. What the clause structure gives (`initial_tt_ranks`) is: **19** for clause
0 (the cut after `(a_0, b_0)` only carries `a_0 + b_0 in 0..18`), **20** for every middle
clause (`c_in + a + b in 0..19`), and **2** for the top clause (one carry bit) — and 20
again after all `N` merges, at every `N`.

**The three tags do not start from the same `K0`, and that is the point.** APRICOT and fuzzy
consume the `N+1` categorical clause factors directly. SDD first has to *ground* them into
Boolean indicator literals with exactly-one constraints, so what `compile_sequential`
actually folds is the CNF: **388 / 5,248 / 53,848 clauses** over 42 / 330 / 3,210 literals
at `N = 1 / 10 / 100`. Its `K0` is therefore ~500x APRICOT's at `N=100`, and that grounding
happens *before* the `-[KC]->` arrow starts. It is not overhead the tag hides — the CNF
size is why the SDD compile costs 25.4s against APRICOT's 9.4s, and why the circuit ends up
at 494k nodes against 282k TT parameters.

| N | method | tag | artifact | params | MC estimate | exact MC | MC ratio | WMC ratio (med) | WMC log err (med) | cpu | cuda |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | apricot | `2 -[TT-SVD (19)]-> -[1x (19)]-> 1` | 1 TT, rank 19 | 2,400 | 1.0000e+2 | 1.0000e+2 | 1 | 1.000000 | 2.0e-07 | 0.01s | 0.08s |
| 1 | sdd | `388 -[KC]-> 1` | 1 circuit (42 lits) | 1,049 nodes | 1.0000e+2 | 1.0000e+2 | 1 | 1 | 0 | 0.03s | - |
| 1 | fuzzy | `2` | 2 raw clauses | 2,020 | 1.0000e+2 | 1.0000e+2 | 1 | **1.990** | **6.9e-01** | - | - |
| 10 | apricot | `11 -[TT-SVD (20)]-> -[10x (20)]-> 1` | 1 TT, rank 20 | 27,780 | 1.0000e+20 | 1.0000e+20 | 1 | 0.999998 | 2.4e-06 | 0.13s | 0.23s |
| 10 | sdd | `5248 -[KC]-> 1` | 1 circuit (330 lits) | 31,828 nodes | 1.0000e+20 | 1.0000e+20 | 1 | 1 | 0 | 0.92s | - |
| 10 | fuzzy | `11` | 11 raw clauses | 38,020 | 1.0000e+20 | 1.0000e+20 | 1 | **1030** | **6.9e+00** | - | - |
| 100 | apricot | `101 -[TT-SVD (20)]-> -[100x (20)]-> 1` | 1 TT, rank 20 | 281,580 | 9.9977e+199 | 1.0000e+200 | 0.999766 | 1.00059 | 5.9e-04 | **9.36s** | 16.33s |
| 100 | sdd | `53848 -[KC]-> 1` | 1 circuit (3210 lits) | 493,933 nodes | 1.0000e+200 | 1.0000e+200 | 1 | 1 | 0 | 25.43s | - |
| 100 | fuzzy | `101` | 101 raw clauses | 398,020 | 1.0000e+200 | 1.0000e+200 | 1 | **1.30e+30** | **6.9e+01** | - | - |

Exact MC is `10**(2N)`: every assignment of the `2N` input digits extends to exactly one
model. `params` is `sum_k r_k n_k r_{k+1}` for APRICOT, node count for SDD, and clause-table
entries for fuzzy (which compiles nothing).

**The WMC columns are the discriminating fidelity metric; the MC column is not.** Fuzzy's
model count — per `apricot.fuzzy.xfuzzy_mc`, the product over clauses of the probability that
a uniformly random assignment satisfies the clause, times the number of assignments — is
**exact on this program at every `N`** (to 4e-15): the per-clause satisfying fractions
telescope against the world count. So the unweighted count cannot distinguish fuzzy from
an exact compiler here. The WMC columns probe the same artefacts against **64 random
weight draws** (each input and output digit an independent Dirichlet(1) distribution,
carries marginalized; one fixed seed shared by every method; the exact SDD is the
reference — see `experiments/utils/wmc_bench.py`), and report the median of
`WMC_method / WMC_sdd` and the median `|log` error`|`. There fuzzy is off by ~`2**N` —
1.99, 1030, 1.30e30 at `N = 1, 10, 100` against `2**N` = 2, 1024, 1.27e30 — one factor
of ~2 per severed carry, because each carry is counted by both clauses that touch it while
carrying weight 1. That is the same double counting that makes fuzzy's marginals wrong,
visible with no network involved — but only under weights; at uniform weights it cancels.
APRICOT's WMC error stays at float32 noise (2e-7 to 5.9e-4), matching its MC ratio.

**SDD is exact** (<=5.7e-14, floating point only). **APRICOT is near-exact and drifts slowly
with N** — 6e-8, 2.6e-6, 2.3e-4 — from accumulated float32 rounding over the sequential
merges, *not* rank truncation. It cannot be truncation: TT-SVD reaches rank 19/20 against a
cap of 500 and the merged result is still rank 20, so no singular value is ever discarded,
at any `N`. That flat rank is the whole point of the chain order.

**APRICOT is the more compact artifact and the cheaper compile**: at `N=100`, 282k parameters
against SDD's 494k nodes, in 9.4s against 25.4s. Its parameter count grows linearly
(~2.8k per digit).

**CPU beats CUDA for the APRICOT compile at every size** (9.36s vs 16.33s at `N=100`). The
cores are tiny at rank <=20, so kernel-launch overhead dominates and there is never enough
work for the GPU to win. SDD is pysdd, CPU-only by construction.

## Eliminating the carries during the multiplication (`eliminate_carries`)

Each carry `C_i` occurs in exactly **two** clauses (`i` and `i+1`) and is read out with
uniform weight, so by the distributive law it can be summed out as soon as those two are
multiplied, instead of riding along as a TT mode — that is `ProductAPRICOT`'s eager
elimination (`eliminate_names`). Here it applies to *every* carry, so the whole program
collapses to a **single TT factor over the `3N+1` digit modes**.

It costs nothing in rank. A cut of the conjunction only ever has to carry one carry bit,
whether that bit is an explicit mode or has been summed out, so the bond dimension is the
same either way. Measured at `N=15` (CPU compile, `cuda` inference, batch 32):

| | TT factors | modes | max rank | compile | marginals (`N+1` calls) | loss (full contraction) |
|---|---|---|---|---|---|---|
| carries kept (`reduce_to=2`)   | 2 | 34 + 32 | 20 | 0.04s | 562 ms | 33.9 ms |
| carries eliminated (`reduce_to=1`) | 1 | 46 | 20 | 0.27s | **291 ms** | **17.6 ms** |

Exact in both cases (`<2e-6` vs the dense reference at `N <= 4`). So it is a free ~2x at
inference; it is off by default only because the runs tabulated below predate it.

**It requires `fixed_var_order=true`**, for a reason worth spelling out.

`ProductAPRICOT` normally moves the to-be-eliminated variables to the **front** of the
variable order. That is *not* needed for elimination to be correct: the exact route is
"multiply the two TTs, sum the mode out (exact and rank-reducing), round", and where the
mode sat does not matter. The front-move protects the *fallback* route — when the exact
Hadamard product would exceed `max_elim_gib`, `hround_eliminate` forms and truncates the
product in one sweep, and the bonds *before* the eliminated mode are then truncated
against the still-un-marginalized product, i.e. minimizing error in the wrong tensor.
Position 0 leaves no such bond.

Here that fallback never fires: all `N` eliminations log `via exact` (ranks `20 x 20 -> 20`,
product ~0.001 GiB), so the safeguard buys **zero** accuracy — measured error is `1.25e-6`
with the chain order vs `1.79e-6` with the front-move, both float32 noise. What it costs is
everything else, because `var_order` is the single global mode layout driving each factor's
TT-SVD, every broadcast and every rounding in the multiplication tree: moving the carries
to the front takes `cost_sigma` from **0 to 465**, which is where the `20 -> 80` rank and
the `0.27s -> 6.7s` compile come from.

So `ProductAPRICOT` now treats an explicitly-supplied `var_order` as a directive and leaves
the eliminated variables where the caller put them (`apricot/mult.py`). The front-move still
applies when the order was solved for — where the exact product genuinely may not fit
(MNISTMul's `s`/`p` latents), it is the right default.

## The three methods

All three produce, per output digit, `p(Y_k | images)` (used for the reported metrics),
and all three train on the **same objective** — the conditional WMC with the true sum
digits as evidence, `p(correct sum | images)` — so the only difference is the carries:

* **APRICOT** compiles the conjunction into `reduce_to` rounded TT factors and marginalizes
  the carries **jointly** (`main_apricot.py`).
* **SDD** compiles the CNF into a single circuit and marginalizes them jointly too
  (`main_sddaco.py`); the marginals are read off `d log WMC / d log p(lit)` in one
  backward pass.
* **Fuzzy** takes the **product of per-clause WMCs**, so each clause marginalizes its
  adjacent carries independently (`main_fuzzy.py`).

Verified numerically (`N = 1, 2, 4`, random softmaxes): apricot's loss, SDD's loss and the
dense reference `dense_joint_wmc` agree to 6 decimals, and their per-digit marginals to
`2e-7`. The comparison is apples-to-apples by construction.

> **CNF weighting note.** `cnf.build_log_lit_probs` gives **negative literals weight 1**.
> With the exactly-one constraints a model's weight is then exactly
> `prod_v p_v(value_v)`, i.e. the circuit computes the same WMC as the tensor program.
> (`experiments/mnistmul/cnf.py` follows the same convention; weighting negative
> literals by `1 - p` instead would multiply every model by an extra value-dependent
> factor and break the `d log WMC / d log p(lit) == p(lit)` identity used to read the
> marginals.)

## Why fuzzy fails on this task

The carries are auxiliary latents introduced only to localize the constraint, and each is
*shared* by two adjacent clauses. Marginalizing them per-factor severs the chain:

* `Y_0`'s clause has no incoming carry, so `p(Y_0)` is exact — but with `C_0`
  marginalized, the only thing supervised is `A_0 + B_0 mod 10`. The tens information
  leaves through `C_0` and never comes back.
* A middle clause `A_i + B_i + C_{i-1} = Y_i + 10 C_i` admits *both* incoming carries, so
  it spreads `Y_i`'s mass instead of pinning it.
* The top clause is `C_{N-1} = Y_N` alone; with `C_{N-1}` marginalized uniformly,
  `p(Y_N) = (0.5, 0.5, 0, ..., 0)` **regardless of the input** — literally zero gradient
  about the images.

`tests/test_mnistadd_programs.py` pins all three statements down.

Note this is a property of the *carry-decomposed* program, not of MNISTAdd per se: a fuzzy
baseline on the monolithic `A + B = Y` relation would not have this problem, but that
relation is what does not scale.

`fuzzy_loss=marginal_ce` switches the baseline to the per-digit cross-entropy of the
renormalized per-factor marginals (the MNISTMul setup) instead of the product-WMC loss.

## Files & running

* `programs.py` — the clauses, the chain order, the reference addition and the marginal
  helpers (`fuzzy_output_marginals`, `dense_joint_wmc`).
* `cnf.py` — the CNF encoding and the vtree literal order (`#models == 10 ** (2N)`).
* `data.py` — MNISTAdd dataset: MNIST images chunked `2N` at a time into two numbers
  (LSB first), label = sum.
* `train_common.py` — the shared training loop; the method-specific pieces are
  `marginal_fn` and `external_loss_fn`.
* `main_apricot.py` / `main_sddaco.py` / `main_fuzzy.py` — the three methods (configs
  `confs/mnistadd.yaml`, `confs/mnistadd_sddaco.yaml`, `confs/mnistadd_fuzzy.yaml`).
* `bench_compile.py` — compilation and weighted-inference benchmark (tags, ranks, params,
  MC/WMC error, per-device compile time). Training-free.

```bash
python -m experiments.mnistadd.main_apricot   N=2 device=cuda:0 use_wandb=false
python -m experiments.mnistadd.main_sddaco N=2 device=cuda:1 use_wandb=false
python -m experiments.mnistadd.main_fuzzy  N=2 device=cuda:2 use_wandb=false

python -m experiments.mnistadd.bench_compile --N 1 10 100 --device cpu cuda:0
```

The paper runs (`N in {1, 10, 100}`, 10 seeds) are in `scripts/jobs/mnistadd.txt`; `N=100`
uses `batch_size=8` and `eliminate_carries=true`.

### `apricot_loss`

`logclamp` (the default here) reports `log(m.clamp(eps)) + s`, i.e. the **true** log-WMC,
matching what the SDD baseline reports. `clipped_log` clamps the log-WMC itself to
`[log eps, 0]`; from `N = 4` up the correct sum's probability starts far below `eps = 1e-8`,
so that loss sits pinned at `-log eps = 18.42` and tells you nothing (its gradient still
flows — only the reported value is clipped).

## Reading the marginals: one backward pass, not `N+1` contractions (`marginal_mode`)

The per-digit marginals used for the metrics were originally computed by one weighted
inner product per digit, keeping `y_k` — `N+1` separate contractions of a `(3N+1)`-mode TT
per batch. At `N=100` that is **607 s/epoch**, dwarfing the loss and the CNN.

The WMC is multilinear in each variable's weight vector, so with `y_k` fed all-ones
`WMC = sum_v p_{y_k}(v) M_k(v)`, and therefore `d WMC / d p_{y_k}(v)` **is** the
unnormalized marginal `M_k(v)` — every digit at once, from a single contraction plus one
backward pass. (Exactly the identity `main_sddaco.py` already used on its circuit.)

| N | \|autograd - scan\| | \|autograd - dense\| | autograd | scan |
|---|---|---|---|---|
| 2 | 8.2e-08 | 8.9e-08 | 9 ms | 14 ms |
| 4 | 1.1e-07 | 1.2e-07 | 15 ms | 40 ms |
| 15 | 2.1e-07 | - | 51 ms | 430 ms |
| 100 | 3.1e-07 | - | **343 ms** | 19111 ms |

`marginal_mode=autograd` is the default; `scan` is kept as the cross-check. End to end this
took `N=100` from 607 to **50 s/epoch** (12x; the marginals stopped being the bottleneck),
which is what made a 100-epoch run there affordable at all. The same trick applies to any
APRICOT program wanting per-variable marginals.

## Elimination changes speed, not learning

Controlled A/B at `N=15` — same `seed`, same network init (`reseed_after_compile=false`),
carries kept vs eliminated:

| | input digit acc | sum acc | output number acc | wall clock |
|---|---|---|---|---|
| carries kept | 0.990 | 0.736 | 0.733 | 68.0 s/epoch |
| carries eliminated | 0.991 | 0.730 | 0.727 | 47.5 s/epoch |

Identical to within 0.006, as required: the two are the same computation to ~1e-6.
`eliminate_carries` buys **1.4x faster epochs** (1.9x on the TT contractions alone, diluted
by the CNN forward/backward it does not touch) at the cost of a slower compile.
