# CLEVR — relational constraints over the objects of a scene

> Design notes for this task. The commands used for the paper are in the top-level
> [README](../../README.md).

A scene holds $m$ objects. A perception network predicts, for each object, a distribution
over its attributes. The constraint compares objects **to each other** — never to a fixed
description — and that is what makes it expensive to compile.

This is the same constraint family as `experiments/visudo/`, with one change: there, the
number of cells and the number of values are both 9. Here they are **independent knobs**.

## Symbols

| symbol | meaning | domain |
|---|---|---|
| $A$ | the attributes that count, a subset of shape/colour/material/size | — |
| $D$ | number of possible keys, $D=\prod_{a\in A}\lvert\mathrm{dom}(a)\rvert$ | 2 … 96 |
| $m$ | objects in the scene | 3 … 10 |
| $K_i$ | **key** of object $i$ — its attribute tuple restricted to $A$ | $D$ |
| $U_v$ | key $v$ occurs somewhere in the scene | 2 |
| $S_{v,i}$ | key $v$ occurs among objects $1..i$ (running form of $U_v$) | 2 |
| $T_v$ | how many of the keys $0..v$ occur (running sum) | $m+1$ |
| $Y$ | the supervised output | see below |

$K_i$ is the latent the network predicts: $p(K_i = v)$ is the product of the per-attribute
softmaxes over the attributes in $A$. Everything else is auxiliary and marginalized — the
role the **carries** play in MNISTAdd.

Two objects **match** when their keys are equal:

$$\mathrm{match}(i,j) \;\equiv\; K_i = K_j$$

With CLEVR-Hans attributes (3 shapes, 8 colours, 2 materials, 2 sizes), $A$ selects $D$:
$\{\text{colour}\}\to 8$, $\{\text{colour},\text{shape}\}\to 24$,
$\{\text{colour},\text{shape},\text{size}\}\to 48$, all four $\to 96$.

## Program 1 — `diff` (**ClevrDiff**)

One clause per pair of objects, $\binom{m}{2}$ in total, each with scope $\{K_i,K_j\}$ and
a $D\times D$ table:

$$\Phi_{\mathrm{alldiff}} \;=\; \bigwedge_{1\le i<j\le m} \neg\,\mathrm{match}(i,j)$$

This is the same factor as `experiments/visudo/programs.py::DistinctPairProgram`, which
this module imports; the constraint graph is the complete graph on $m$ objects rather than
sudoku's rows/columns/boxes.

Read under different evidence it gives two tasks: $Y=1$ when the conjunction holds (all
objects different), $Y=0$ when it fails (some pair matches). Exact model count

$$\#\Phi_{\mathrm{alldiff}} = D(D-1)\cdots(D-m+1), \qquad \#\neg\Phi_{\mathrm{alldiff}} = D^m - \#\Phi_{\mathrm{alldiff}}$$

**No auxiliary latents are needed here**, because "all different" *does* decompose into
pairwise constraints. The output is a single bit.

## Program 2 — `countdiff` (**ClevrCountDiff**)

Now the output is the **number of distinct kinds** of object in the scene:

$$Y \;=\; \bigl\lvert \{K_1,\dots,K_m\} \bigr\rvert \;\in\; \{1,\dots,m\}$$

Conceptually it is two steps. First, for each possible key $v$, does it occur at all?
Second, add those up:

$$U_v \;=\; \bigvee_{i=1}^{m} [\,K_i = v\,], \qquad\qquad Y \;=\; \sum_{v=0}^{D-1} U_v$$

That is the whole program. **Both steps are then written in running form** — not because
the semantics need it, but because the flat factors above are too large to materialize at
the sizes of interest (see the next section):

$$
\begin{aligned}
S_{v,1} &\;\Leftrightarrow\; [\,K_1 = v\,] \\
S_{v,i} &\;\Leftrightarrow\; S_{v,i-1} \,\vee\, [\,K_i = v\,] & i &= 2,\dots,m \\[2pt]
T_0 &\;=\; S_{0,m} \\
T_v &\;=\; T_{v-1} + S_{v,m} & v &= 1,\dots,D-1 \\[2pt]
Y &\;=\; T_{D-1}
\end{aligned}
$$

so that $S_{v,m} = U_v$ and $T_{D-1} = \sum_v U_v$. That is $Dm + D + 1$ clauses.

**Worked example** ($m=3$, $D=3$, keys $K = (2,0,2)$):

| | $i=1$ | $i=2$ | $i=3$ | $U_v = S_{v,3}$ |
|---|---|---|---|---|
| $S_{0,i}$ | 0 | 1 | 1 | 1 |
| $S_{1,i}$ | 0 | 0 | 0 | 0 |
| $S_{2,i}$ | 1 | 1 | 1 | 1 |

then $T_0 = 1$, $T_1 = 1 + 0 = 1$, $T_2 = 1 + 1 = 2$, so $Y = 2$ — the two distinct keys
$\{0,2\}$. Correct.

"All different" is the special case $Y = m$. Exact model count $D^m$: every assignment of
the $m$ keys determines every $S$ and $T$, so it extends to exactly one model — the same
check as MNISTAdd's $10^{2N}$.

## Why the obvious encodings break, and which latents are actually necessary

**Without any latents.** For `diff` nothing is needed — all-different *is* a
conjunction of pairwise constraints. For `countdiff` there is no such decomposition: $Y$ is a
function of the whole partition of objects into equal-key classes, not a sum of pairwise
terms, so the direct factor has scope $\{K_1,\dots,K_m,Y\}$ and $D^m(m+1)$ entries. At
$D=96, m=6$ that is $5.5\times 10^{12}$ entries — 22 TB in fp32. This is the same wall
MNISTMul's `carry` program hits at $N=3$ (19.4 GiB), and the fix is the same one: turn the
intermediates into real latents.

**The two steps behave completely differently, and only one of them needs a chain.**

*The OR step does not.* Written directly over the keys, $\{K_1..K_m, U_v\}$ has $2D^m$
entries — but that is an artefact of keeping the $D$-valued $K_i$ in scope. Decode each key
into a binary first,

$$b_{v,i} \;\Leftrightarrow\; [\,K_i = v\,] \qquad \text{scope } \{K_i, b_{v,i}\},\; 2D \text{ entries}$$

and the OR becomes a factor over $m$ **binary** variables, $2^{m+1}$ entries — 128 at
$m=6$, 2048 at $m=10$. Perfectly materializable at any renderable scene size.

*The sum step does.* $Y = \sum_v U_v$ has scope $\{U_0..U_{D-1}, Y\}$ and $2^D(m+1)$
entries. The $U_v$ are already binary, so there is no decoding trick left — the only way to
shrink the scope is partial sums. At $D=96$ the flat factor is $5.5\times10^{29}$ entries,
so this step is genuinely recursive.

| factor | scope | entries | $D{=}6,m{=}4$ | $D{=}24,m{=}5$ | $D{=}96,m{=}6$ |
|---|---|---|---|---|---|
| flat $Y$, no latents | $\{K_1..K_m,Y\}$ | $D^m(m+1)$ | 6,480 | 4.8e7 | **5.5e12** |
| flat $U_v$ over keys | $\{K_1..K_m,U_v\}$ | $2D^m$ | 2,592 | 1.6e7 | **1.6e12** |
| **flat $U_v$ over decoded bits** | $\{b_{v,1..m},U_v\}$ | $2^{m+1}$ | 32 | 64 | **128** |
| decoder $b_{v,i}$ | $\{K_i,b_{v,i}\}$ | $2D$ | 12 | 48 | 192 |
| flat $Y=\sum_v U_v$ | $\{U_0..U_{D-1},Y\}$ | $2^D(m+1)$ | 320 | 1.0e8 | **5.5e29** |
| chained $S_{v,i}$ | $\{S_{v,i-1},K_i,S_{v,i}\}$ | $4D$ | 24 | 96 | 384 |
| chained $T_v$ | $\{T_{v-1},S_{v,m},T_v\}$ | $2(m+1)^2$ | 50 | 72 | 98 |

So the minimum is: **decode + flat OR + recursive sum**. Only the sum is forced to be
recursive, and only because $D$ — not $m$ — is large.

**The $S_{v,i}$ chain is not a third thing; it is the flat OR in low-rank form.** The OR
tensor $\bigvee_i [K_i = v] = 1 - \prod_i (1 - [K_i = v])$ is a constant minus a rank-1
term, so it has TT rank 2 over the $K_i$ modes — and conjoining the chain clauses and
summing out the $S_{v,i}$ reproduces exactly that rank-2 TT. Chaining and decoding are two
ways of writing the same factor with small explicit tables; the chain keeps every scope at
arity 3 and needs no decoder variables, the decode-and-OR keeps the dependency depth at 1.
Both carry $\sim Dm$ auxiliary binaries. The chain is what is implemented, because it
mirrors MNISTAdd's carries; the decoded form is the natural alternative if the chain's depth
turns out to hurt the variable ordering.

A **balanced tree** is the other option for the sum — an adder tree over keys rather than a
chain — with the same factor count and depth $\log D$ instead of $D$.

## Why this is the interesting program

$S_{v,i}$ is the carry analogue: auxiliary, marginalized, and shared by exactly two
adjacent clauses of its chain. Fuzzy takes the product of per-clause WMCs, so it
marginalizes each $S_{v,i}$ independently and a clause stops knowing whether key $v$ was
already seen — the same severing that breaks MNISTAdd, with the top clause $Y = T_{D-1}$
going near-uniform regardless of the images.

But the structure differs from MNISTAdd in the way that matters. There the carries form a
**path**, so a cut carries one carry value and the exact TT rank is 20 at every $N$. Here
the $D$ chains are **coupled through the shared $K_i$** — every object variable appears in
all $D$ chains — so a cut must carry the *set* of keys seen so far, $\binom{D}{i}$ values.
That is the whole difference between "SDD is exact and cheap at $N=100$" and "SDD needs 45M
nodes at $m=5, D=96$".

## Ground truth

Unweighted, in closed form: $D(D-1)\cdots(D-m+1)$ for all-different, $D^m$ for the count
program, and for a given output value

$$\#\{K : Y = t\} \;=\; D(D-1)\cdots(D-t+1)\cdot S(m,t)$$

with $S(m,t)$ the Stirling number of the second kind.

Weighted, under independent per-object key distributions $p_i$, the all-different WMC is a
rectangular permanent, obtained exactly by a subset DP over objects in $O(D\,2^m m)$:

$$\mathrm{dp}_v[S] \;=\; \mathrm{dp}_{v-1}[S] \;+\; \sum_{i\in S} \mathrm{dp}_{v-1}[S\setminus\{i\}]\; p_i(v)$$

comfortable to $m \approx 16$, validated against pysdd to $4\times10^{-15}$. The count
distribution needs the same DP carrying a distinct-count index, $O(D\,3^m m)$.

Asymptotically the weighted count is $\#P$-hard (it is a permanent), so this is a family
where exact compilation is provably out of reach while an exact reference still exists at
the sizes benchmarked.

## Identifiability — read before using $Y$ for concept learning

Both programs are **invariant under any relabelling of the key space**: if the network
learns $\hat K = \pi(K^\star)$ for a bijection $\pi$, neither "all different" nor the number
of distinct kinds changes. So these labels carry **no information about which colour is
red**.

MNISTAdd does not have this problem — addition has arithmetic structure that pins the
digits down. Here it means concept accuracy can only be reported *up to a per-attribute
permutation* (Hungarian matching on the confusion matrix), and the perception-ceiling
comparison against direct attribute supervision is not apples-to-apples.

For compilation (which is what `bench_compile.py` measures) this is irrelevant — model
counts do not care. For a training run it matters, and the fix is to name a value
somewhere: either output *which* kind repeats ($D+1$ classes, symmetry broken, still the
same constraint family) or conjoin a CLEVR-Hans-style anchor such as "the scene contains a
red object", which is existential over a named value and compiles for free.

## Data

The training runs use object crops from [CLEVR-Hans3](https://github.com/ml-research/CLEVR-Hans)
(`clevr_hans_data.py`): each scene JSON gives every object's bounding box and attributes, so
crops, concept ground truth and a perception ceiling come for free. Scenes are re-assembled
from crops (`ClevrResampledScenes`), which allows any $m$. See `diff/README.md` and
`countdiff/README.md` for the exact protocol.

## Files & running

* `diff/README.md`, `countdiff/README.md` — protocols for the learning experiments:
  dataset construction, models, training, metrics.
* `programs.py` — symbols, both factor sets, and the exact references
  (`log_mc_exact`, `permanent_dp`, `count_dist_dp`, `exact_count_dist`, `fuzzy_log_wmc`).
* `cnf.py` — CNF encoding of both programs, for SDD.
* `bench_compile.py` — compilation / weighted-inference benchmark: apricot vs sdd vs fuzzy over $m$.
* `methods.py` — the three inference layers (fuzzy / SDD / APRICOT) and the crop encoder.
* `train_resampled.py` — learning runs, one independent encoder per $(\text{method}, m)$.

```bash
python -m experiments.clevr.bench_compile --program diff      --attrs 24 --m 2 4 8 --rmax 256 --device cuda:0
python -m experiments.clevr.bench_compile --program countdiff --attrs 12 --m 2 4 8 16 --rmax 512 --device cuda:0
```
