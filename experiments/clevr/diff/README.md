# CLEVR Diff

How to build the CLEVR Diff benchmark and evaluate a model on it. Code is in
`experiments/clevr/`. Background on the constraint family is in `../README.md`.

## Task

A scene is an unordered set of $m$ object images. Each object $i$ has a **key** $K_i$, its
(shape, colour) pair, so there are $D = 3 \times 8 = 24$ possible keys. The label says
whether all objects are different:

$$
Y = 1 \iff \bigwedge_{1 \le i < j \le m} K_i \neq K_j
$$

The model sees only the object images and is trained only on $Y$. The keys are used only
to score concept accuracy.

## Data

Objects come from [CLEVR-Hans3](https://github.com/ml-research/CLEVR-Hans). Each object is
cropped from its scene image using the bounding box in the scene annotations, squared
around its centre, and resized to $32 \times 32$. Only the train and test splits are used.
CLEVR-Hans' own class labels are ignored.

Scenes are **assembled** from these crops rather than taken from the rendered images.
This allows any $m$ and enough scenes per $m$. For each scene:

1. Draw $m$ distinct keys.
2. With probability $1/2$, copy one key over another, so exactly one pair matches
   ($Y = 0$). Otherwise $Y = 1$.
3. Pick a random crop of the right key for each object.

The label is therefore balanced. Training scenes use only train-split crops and test
scenes only test-split crops. There are 10,000 training and 2,000 test scenes, generated
once from a fixed data seed, so every method and run sees the same scenes. Since objects
are recombined, scene-level effects such as shared lighting or occlusion are absent, and
perception difficulty is the same at every $m$.

## Methods in the paper

A CNN maps each crop to a distribution $p_i$ over the 24 keys. The methods differ only in
how they compute $p(Y = 1)$ from these:

- **Exact** (computed by SDD, approximated by APRICOT):
  $p(Y{=}1) = \sum_{K \,:\, K_i \neq K_j \;\forall i<j} \; \prod_i p_i(K_i)$
- **Fuzzy**: the product of the pairwise clauses taken separately,
  $\prod_{i<j} \bigl(1 - \sum_k p_i(k)\, p_j(k)\bigr)$
- **SDD**: the CNF compiled to an SDD and evaluated exactly.
- **APRICOT**: the constraint compiled to a tensor-train with maximum rank 256.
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
- **Greedy readout accuracy:** take the most likely key per object and apply the rule.
- **Concept accuracy:** per-object key accuracy **up to a relabelling of the keys**. The
  label is unchanged if all keys are renamed consistently, so training on $Y$ can only
  identify keys up to such a renaming. Use the renaming that maximises accuracy,
  found by Hungarian matching on the confusion matrix.

The paper's numbers were evaluated with BatchNorm in training mode, i.e. using test-batch
statistics.

Run $m \in \{2, 4, 8, 16\}$ (at most $D = 24$). SDD does not compile beyond $m = 8$.

## Running

```bash
uv run python -m experiments.clevr.train_resampled \
    --method apricot --rmax 256 --program diff --key-attrs shape,colour --m 8 --seed 0
```

`--method` is one of `fuzzy`, `sdd`, `apricot` or `supervised`. The defaults match the
setup above. To evaluate your own model, load the scenes with
`ClevrResampledScenes(split, m, attrs=["shape", "colour"], program="diff")` from
`clevr_hans_data.py`.
