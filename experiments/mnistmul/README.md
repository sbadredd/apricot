# MNISTMul — fuzzy vs SDD vs APRICOT

> Design notes for this task. The commands used for the paper are in the top-level
> [README](../../README.md).

==Variables== for 2 numbers of $N$ digits:
* We represent the two input numbers $A=\sum\limits_{i=0}^{N-1} A_i 10^i$ and $B=\sum\limits_{i=0}^{N-1}B_i 10^i$ using $2N$ categorical variables $A_0, \dots, A_{N-1},B_0,\dots,B_{N-1}$ each with domain $\{0,\dots,9\}$
* We represent the output $Y=\sum\limits_{i=0}^{2N-1} Y_i 10^i$ as $2N$ categorical variables $Y_0,\dots,Y_{2N-1}$ each with domain $\{0,\dots,9\}$
* We introduce $2N-1$ **carry variables** $C_0,\dots,C_{2N-2}$, each with domain $\{0,\dots,9N\}$ except for $C_0,C_{2N-2} \leq 8$ 

Define the following helpers to write the programs
* Taking $N=4$ as an example:
	* $z_0 := A_0B_0$
	* $z_1 := A_1B_0+A_0B_1$ 
	* $z_2 := A_2B_0+A_1B_1 + A_0B_2$
	* $z_3 := A_3B_0+A_2B_1+A_1B_2+A_0B_3$
	* $z_4:= A_3B_1+A_2B_2+A_1B_3$
	* $z_5=A_3B_2+A_2B_3$
	* $z_6:=A_3B_3$
* For general $N$ 
	* $z_k:= \sum\limits_{i+j=k} A_iB_j$ 

Write the ==clauses==
* Each output digit is fixed by a local relation between the partial sum $z_k$, the incoming carry $C_{k-1}$, the digit $Y_k$, and the outgoing carry $C_k$: $$ z_k + C_{k-1} = Y_k + 10\,C_k \qquad (k=0,\dots,2N-1) $$ with conventions $z_k=0$ for $k \geq 2N-1$,  $C_{-1}:=0$ and $C_{2N-1}:=0$ 
* for $N=4$ this gives:
	* $z_0 = Y_0 + 10\,C_0$
	* $z_1 + C_0 = Y_1 + 10\,C_1$
	* $z_2 + C_1 = Y_2 + 10\,C_2$
	* $z_3 + C_2 = Y_3 + 10\,C_3$
	* $z_4 + C_3 = Y_4 + 10\,C_4$
	* $z_5 + C_4 = Y_5 + 10\,C_5$
	* $z_6 + C_5 = Y_6 + 10\,C_6$
	* $C_6 = Y_7$  
* There are $2N$ clauses, one per output digit. Each clause has a scope $\phi(z_k) \cup\{C_{k-1}, Y_k, C_k\}$.
	* There are adjacent dependencies between the carries which are negligible
	* *But*, there are wide dependencies through the helpers $z_k$. The widest dependence ranges over all $2N$ inputs in the middle point $z_{N-1}$ 

## Carry domains (implementation note)

The README line "$C_0, C_{2N-2} \leq 8$" is **incorrect for the top carry**: e.g. $99 \times 99 = 9801$ gives $C_{2N-2} = Y_{2N-1} = 9$. Instead we use a provably-safe per-position bound
$$C_k \leq \left\lfloor \tfrac{z_k^{\max} + C_{k-1}^{\max}}{10}\right\rfloor, \qquad z_k^{\max} = 81 \cdot \#\{(i,j): i+j=k\},$$
which by induction satisfies $C_k \leq 9N$. For $N=2$ this yields carry domains $|C_0|=9,\ |C_1|=18\ (C_1 \in \{0,\dots,17\}),\ |C_2|=10$.

## APRICOT (exact) vs Fuzzy (per-factor) — the carry limitation

Both methods use the **same** factor program above and produce, per output digit, a distribution $p(Y_k \mid \text{images})$; they are trained with per-digit cross-entropy against the true product digits. The only difference is how the carries are marginalized:

* **APRICOT** compiles the conjunction of all factors and marginalizes the carries **jointly**, giving the *exact* marginal $p(Y_k \mid \text{images})$.
* **Fuzzy** takes the product of per-factor WMCs, so each factor marginalizes its adjacent carries **independently**.

The carries $C_k$ are auxiliary latent variables introduced only to localize the wide constraint, and each is *shared* by two adjacent clauses. Marginalizing them per-factor severs the carry chain, so a clause no longer sees the carry value its neighbor produced. Concretely, with a perfectly confident network on $A=13, B=42$, factor $f_2$ ($4 + C_1 = Y_2 + 10 C_2$) admits **both** $(C_1{=}1, C_2{=}0)$ and $(C_1{=}11, C_2{=}1)$, whereas the joint pins $C_1{=}1$ via $f_1$. This also makes the per-factor WMC **unnormalized** (it can exceed 1: here the WMC of $f_2$ is 2).

**Design decision (option 1):** we keep the shared-carry factorization for the fuzzy baseline and simply **renormalize each per-factor marginal over the 10 output classes**. This does *not* fix the bias — even with a perfect network the middle output digits have an irreducible error floor (for $N=2$, $f_1$ spreads $Y_1$'s mass over 9 values, so $p(Y_1{=}\text{true}) = 1/9$). We accept this: it is a legitimate, reportable limitation of fuzzy on a task with shared marginalized auxiliaries, and it is exactly the gap APRICOT's joint contraction closes.

## Files & running

* `programs.py` — shared helpers: carry-domain bounds, reference multiplication, variable
  names, and the marginal helpers (`fuzzy_output_marginals`, `dense_joint_wmc`) validated
  in `tests/test_mnistmul_programs.py`.
* `programs_carry.py` / `programs_latent.py` — the two program formulations (see below).
* `data.py` — MNISTAdd-style dataset: MNIST images chunked `2N` at a time into two numbers (LSB first), label = product.
* `train_common.py` — the shared training loop, `select_program`, and `fixed_var_order`.
* `main_apricot.py` / `main_fuzzy.py` / `main_sddaco.py` — the three methods (configs
  `confs/mnistmul.yaml`, `confs/mnistmul_fuzzy.yaml`, `confs/mnistmul_sddaco.yaml`).
* `eval_mc.py` — compilation fidelity (MC / WMC error, decoding accuracy) without training.

```bash
python -m experiments.mnistmul.main_apricot N=2 program=latent device=cpu use_wandb=false
python -m experiments.mnistmul.main_sddaco N=2 program=latent device=cpu use_wandb=false
python -m experiments.mnistmul.main_fuzzy  N=2 program=carry  device=cpu use_wandb=false
```

MNIST downloads automatically on first use (~64 MB into `data/mnist`).

## How APRICOT computes the joint: rounded multiplication (`reduce_to`, `rmax`)

APRICOT does **not** keep the raw clause factors and multiply their WMCs (that would be fuzzy). It **multiplies the factors together into `reduce_to` TT factors** (default 2) using *rounded* multiplication: each factor is first TT-SVD'd at rank `rmax_init`, and every intermediate product is re-rounded to rank `rmax` (see `confs/apricot/product_apricot.yaml`). The rank caps are what make the merge feasible, and they are the **accuracy/cost knob**: low ranks are cheap but lossy; high ranks approach the *exact* joint. With `reduce_to=2` the whole program becomes 2 TT factors, so computing the per-digit marginal `p(Y_k|inputs)` (joint contraction of those 2 factors, keeping `y_k`) is cheap — no blow-up. This is the point of APRICOT, and `confs/mnistmul.yaml` uses these knobs exactly as `confs/visudo_completion.yaml` does.

Base `N=2`, sweeping the rank (every setting collapses to **2 TT factors**; error = max abs deviation of the per-digit marginals from the exact dense reference; fuzzy's error is **0.25**):

| `rmax_init` / `rmax` | max marginal error | vs. fuzzy (0.25) |
|---|---|---|
| 30 / 60   | 0.38 | worse  |
| 400 / 800 | 0.06 | better |
| 1700 / 3400 | 0.00 | exact |

So APRICOT is a **tunable** approximation of the exact joint: below the middle clause's true rank (1620 at `N=2`) it is lossy — even worse than fuzzy at very low rank — and it reaches the exact marginals once the ranks are large enough. Sweeping `rmax`/`rmax_init` (and `reduce_to`) is the experiment.

## Why the finer factorization still matters at `N>=3` (`programs_latent.py`)

Rounding fixes *inference* cost, but APRICOT still has to **build and TT-SVD each factor**, and the **base** middle clause's dense truth table is `~10^{2N}·(carry dims)` — 1.6e7 at `N=2` but **4.9e9 at `N=3`**, which can't be materialized (19.4 GiB in fp32 — this is exactly the OOM the fuzzy baseline hits at `N=3`). The `latent` program makes the intermediates real latents so every factor is small:

* `p{i}_{j} = A_i·B_j` — tiny factor `[P_ij == A_i·B_j]` (domain 82);
* `s{k}_{L}` — running sums of a position's partial products, chained (`s{k}_2 = P_0+P_1`, `s{k}_L = s{k}_{L-1}+P_{L-1}`);
* the carry clause `[S_k + C_{k-1} == Y_k + 10·C_k]` now over the single small `S_k`.

Same distribution over `Y`; only the factor-graph *structure* differs. These small factors TT-SVD fine, and APRICOT then rounds-multiplies them down to `reduce_to` factors as usual — so `N>=3` is representable and compilable, which the base formulation is not. Note: keep `reduce_to` small (e.g. 2). Leaving `reduce_to`/`rmax` very high leaves many un-merged TT factors, and contracting all of them jointly at inference blows up (~product of their bonds) — the intended path is to *merge* them, not to keep a large factor set.

**The `latent` clauses, concretely.** For `N=1` (`A_0`, `B_0` → 2-digit product `Y = (Y_1, Y_0)`):

```
P_00 = A_0 · B_0            # partial-product factor
P_00 = Y_0 + 10·C_0        # position-0 carry clause  (S_0 = P_00, no incoming carry)
C_0  = Y_1                  # top clause
```

For `N=2` (`A_0,A_1,B_0,B_1`), with running sums `s{k}_L`:

```
P_ij = A_i · B_j                     # for ij in {00,01,10,11}
P_00              = Y_0 + 10·C_0     # pos 0: S_0 = P_00
s1_2 = P_01 + P_10                   # running sum for position 1
s1_2 + C_0        = Y_1 + 10·C_1     # pos 1: S_1 = s1_2
P_11 + C_1        = Y_2 + 10·C_2     # pos 2: S_2 = P_11
C_2               = Y_3              # top clause
```

## Selecting the program (`program=`)

Every script takes `program=` (default `carry`), resolved by
`train_common.select_program(N, program)`, which returns the factor set and the
latent-variable domains (fed all-ones in `named_probs`). Two formulations:

| `program=` | latents | K | use |
|---|---|---|---|
| `carry` | carries only; `z_k = sum_{i+j=k} A_i B_j` inlined into each carry clause | `2N` | wide clauses; only buildable for `N<=2`. The fuzzy baseline. |
| `latent` | `P_ij` **and** running sums, plus the carries | `~N^2 + 2N` | every clause small; **the formulation the results use**, needed for `N>=3` |

## Contracting the factors: `contraction=tree` vs `ve`

Latents keep the *initial* factors small, but under the default `tree` multiplier they
then ride along as TT modes through every subsequent product, inflating both operands for
the rest of the tree. `+contraction=ve` ([`apricot/ve.py`](../../apricot/ve.py)) instead picks at
each step the pair whose merge **closes** the most latents (no other factor mentions them)
and sums those out immediately, so a closed latent never enters another product.

Marginalization is exact and rank-non-increasing, so this changes cost, not semantics. At
`N=3` on `latent` it cuts `logmc_err` 0.777 -> 0.496 at equal rank *and* fits
`rmax=1200`, where `tree` OOMs — reaching 0.333. Use it for `N>=3`.

`+eager_elimination=true` is the older, weaker form (closes latents once, before any
multiplication); `ve` subsumes it and `mult.py` skips the eager pass when `contraction=ve`.
`+eliminate_carries=true` additionally sums out the carries — free at `N<=2` but
counter-productive at `N=3`, where each carry elimination *grows* the scope by chaining
two positions together (kept as an opt-in flag, off by default).

## Fuzzy loses its signal on the latent programs

The fuzzy baseline is the product of per-clause WMCs, so it renormalizes each output digit's marginal from the *single* clause that contains it. This makes the choice of program decisive for fuzzy:

* **`carry`:** `Y_0`'s clause is `A_0·B_0 = Y_0 + 10·C_0`. `C_0` is a deterministic function of `A_0·B_0` (and there is no incoming carry), so marginalizing it loses nothing — `p(Y_0)` is the **exact** marginal and depends directly on the inputs. That informative `Y_0` term (and the partially-informative middle digits) is where fuzzy's training signal comes from.
* **`latent` `P_00`/`S_0`:** `Y_0`'s clause is now `P_00 = Y_0 + 10·C_0`, and `P_00` is marginalized **uniformly over 0..81**, decoupled from the separate `[P_00 = A_0·B_0]` factor. The partial-product latent is a marginalized middleman that severs the only informative link, so `p(Y_0)` becomes ~uniform and carries **no gradient about `A_0,B_0`**.

Measured (confident inputs `A_0=9, B_0=3`, true `Y_0=7`): `carry` fuzzy gives
`p(Y_0) = one-hot at 7`; `latent` fuzzy gives `p(Y_0) ≈ [0.11, 0.11, 0.10, …]`
(`p(Y_0=7) = 0.098 ≈ 1/10`).

In practice this is stronger than "barely trains": on `latent` **no factor at all
couples inputs to outputs**, so the loss has no gradient path and training dies
immediately with `RuntimeError: element 0 of tensors does not require grad`. So the
fuzzy baseline runs on `carry`, and the `latent` program is a apricot/sdd scalability
vehicle.

## CNF / knowledge compilation (SDD, d-DNNF)

The same programs can be grounded into CNF and compiled with SDD or d4 instead of TT. See [README_cnf.md](README_cnf.md) for the encoding, the literal map used to connect the
MNIST probabilities, and a per-program comparison of CNF size, compilation time and
compiled-artifact size.

## Fuzzy's objective (`fuzzy_loss`)

`main_fuzzy.py` now defaults to **`fuzzy_loss=product_wmc`**: the loss is the log of the
*product* of per-clause WMCs with the true product digits as evidence — the fuzzy
(product-t-norm) reading of exactly the conditional log-WMC that `main_apricot.py` and
`main_sddaco.py` maximize. All three methods therefore optimize the same quantity and
differ only in how the shared latents (the carries, and `P_ij`/`S_k` in the latent
programs) are marginalized, which is the comparison this experiment is about.

`fuzzy_loss=marginal_ce` restores the original objective (per-digit cross-entropy of the
renormalized per-factor marginals). The reported metrics are unchanged either way — they
always come from `fuzzy_output_marginals`.

Same convention as `experiments/mnistadd/`.
