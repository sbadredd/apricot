# CLEVR CountDiff

How to build the CLEVR CountDiff benchmark and evaluate a model on it. Code is in
`experiments/clevr/`. Background on the constraint family is in `../README.md`. The data
pipeline, encoder, training and metrics are shared with `../diff/README.md`.

## Task

A scene is an unordered set of $m$ object images. Each object $i$ has a **key** $K_i$, its
(shape, material, size) triple, so there are $D = 3 \times 2 \times 2 = 12$ possible keys.
The label is the number of distinct keys:

$$
Y = \bigl|\{K_1, \dots, K_m\}\bigr| \in \{1, \dots, \min(m, D)\}
$$

The model sees only the object images and is trained only on $Y$. The keys are used only
to score concept accuracy.

The constraint is encoded with auxiliary variables so that no factor gets too large.
$S_{v,i}$ records whether key $v$ appears among the first $i$ objects, and $T_v$ counts
the distinct keys among $0, \dots, v$:

$$
\begin{aligned}
S_{v,i} &\iff S_{v,i-1} \lor [K_i = v] \\
T_v &= T_{v-1} + S_{v,m} \\
Y &= T_{D-1}
\end{aligned}
$$

## Data

Objects come from [CLEVR-Hans3](https://github.com/ml-research/CLEVR-Hans). Each object is
cropped from its scene image using the bounding box in the scene annotations, squared
around its centre, and resized to $32 \times 32$. Only the train and test splits are used.
CLEVR-Hans' own class labels are ignored.

Scenes are **assembled** from these crops rather than taken from the rendered images.
This allows any $m$ and enough scenes per $m$. For each scene, draw $m$ keys uniformly at
random, independently, then pick a random crop of the right key for each object. Do not
sample the label uniformly instead: those scenes are full of duplicates and lead the
encoder to merge keys.

Because keys are uniform, the label distribution is skewed toward high counts. Training
scenes use only train-split crops and test scenes only test-split crops. There are 10,000
training and 2,000 test scenes, generated once from a fixed data seed, so every method and
run sees the same scenes. Since objects are recombined, scene-level effects such as shared
lighting or occlusion are absent, and perception difficulty is the same at every $m$.

## Methods in the paper

A CNN maps each crop to a distribution $p_i$ over the 12 keys. The methods differ only in
how they compute $p(Y = y)$ from these:

- **Exact** (computed by SDD, approximated by APRICOT):
  $p(Y{=}y) = \sum_{K \,:\, |\{K_1,\dots,K_m\}| = y} \; \prod_i p_i(K_i)$
- **Fuzzy**: the product of the clauses with each auxiliary variable summed out
  separately. This makes the output distribution uniform.
- **SDD**: the CNF compiled to an SDD and evaluated exactly.
- **APRICOT**: the constraint compiled to a tensor-train with maximum rank 512, with the
  auxiliary variables summed out during compilation.
- **Supervised** (reference): the same CNN trained on the true keys. It gives the
  perception ceiling.

The training loss is the negative log-likelihood of $Y$.

## Training

| | |
|---|---|
| encoder | 3 conv blocks (conv, BatchNorm, ReLU, max-pool) and a 2-layer MLP head |
| optimiser | Adam, learning rate $10^{-3}$, cosine schedule |
| epochs, batch size | 40 epochs, 32 scenes |
| model selection | none |
| seeds | 10 |

## Evaluation

Report test metrics **after the last epoch**, as mean ± std over 10 seeds:

- **Output accuracy:** the most likely $Y$ under the method's $p(Y \mid \text{scene})$.
- **Balanced output accuracy:** the mean per-class recall of that prediction. Report it
  alongside output accuracy because the labels are skewed.
- **Greedy readout accuracy:** take the most likely key per object and count the
  distinct ones.
- **Concept accuracy:** per-object key accuracy **up to a relabelling of the keys**. The
  count is unchanged if all keys are renamed consistently, so training on $Y$ can only
  identify keys up to such a renaming. Use the renaming that maximises accuracy,
  found by Hungarian matching on the confusion matrix.

The paper's numbers were evaluated with BatchNorm in training mode, i.e. using test-batch
statistics.

Run $m \in \{2, 4, 8, 16\}$. SDD does not compile beyond $m = 4$.

## Running

```bash
uv run python -m experiments.clevr.train_resampled \
    --method apricot --rmax 512 --program countdiff --key-dist natural --m 16 --seed 0
```

`--method` is one of `fuzzy`, `sdd`, `apricot` or `supervised`. The defaults match the
setup above. To evaluate your own model, load the scenes with
`ClevrResampledScenes(split, m, program="countdiff", key_dist="natural")` from
`clevr_hans_data.py`.
