# MNISTMul as a CNF: knowledge compilation (SDD / d-DNNF)

The CNF encoding of MNISTMul and how the two program formulations compare under
knowledge compilation, as an alternative to the TT/APRICOT route in [`README.md`](README.md).

Code: [`cnf.py`](cnf.py) · tests: [`../../tests/test_mnistmul_cnf.py`](../../tests/test_mnistmul_cnf.py)
· DIMACS output: `data/mnistmul/{carry,latent}_{N}.cnf`

The two programs (named for the latent variables they introduce; see
[`README.md`](README.md)). `latent` is the formulation the reported results use:

| program | latents | builder |
|---|---|---|
| `carry`  | carries only — `z_k = sum_{i+j=k} A_i B_j` inlined into the carry clause | `build_carry_cnf` |
| `latent` | partial products `P_ij` **and** running sums `S_k`, plus the carries | `build_latent_cnf` |

(`build_cnf(N, program)` dispatches on the name.)

## Encoding

Every categorical variable `V` is grounded into `|dom(V)|` Boolean indicator literals
with an **exactly-one** constraint (at-least-one + pairwise at-most-one). At-most-one is
*required*: latents are given weight 1 on both polarities so they are summed out, so
without it extra true bits would inflate the model count.

## The four clause types (this is what grows with N)

Every clause in every encoding is one of four kinds. Writing `V^v` for "the indicator
literal asserting `V == v`":

**1. ALO (at-least-one)** — one clause per categorical variable:
```
V^0 | V^1 | ... | V^{d-1}                  (1 clause, width d)
```

**2. AMO (at-most-one)** — `C(d, 2)` clauses per variable, **quadratic in the domain**:
```
~V^u | ~V^v      for every pair u < v       (d(d-1)/2 clauses, width 2)
```

**3. Sum/product relations** — tie a result to its inputs. One clause per *joint input
assignment*, so the count is the product of the operand domains:
```
carry:   ~a_{i1}^{x1} | ~b_{j1}^{y1} | ... | (carry) | y_k^..    (spans 2 m_k digits -> 10^(2 m_k))
latent:  ~a_i^x | ~b_j^y | p_ij^{xy}                             ([P_ij == A_i B_j], 100)
         ~S^u   | ~p^v   | S'^{u+v}                              ([running sum], |dom|^2)
```

**4. Carry clauses** — `[S + C_in == Y + 10 C_out]`, split into a digit part and a carry
part, one of each per `(S, C_in)` pair:
```
~S^s | ~c_{k-1}^t | y_k^{(s+t)%10}
~S^s | ~c_{k-1}^t | c_k^{(s+t)//10}         (2 |S| |C_in| per position)
```

### Where the clauses actually are

Exact counts from `cnf.py` (relation = types 3 + 4):

| N | program | vars | total | ALO | **AMO** | **relation** |
|---|---|---|---|---|---|---|
| 1 | carry  | 49  | 430     | 5  | 216    | 209       |
| 1 | latent | 86  | 1,071   | 6  | 882    | 183       |
| 2 | carry  | 117 | 184,415 | 11 | 594    | **183,810** |
| 2 | latent | 399 | 17,782  | 16 | 12,169 | 5,597     |
| 3 | latent | 1,153 | 85,901 | 30 | 57,028 | 28,843    |

Breaking the *relation* clauses down by kind (N=2 / N=3):

| program | product `P=A·B` | sum `S=S+P` | carry |
|---|---|---|---|
| carry  N=2  | — | — | **183,810** (z inlined into carry) |
| latent N=2  | 400 | 1,369 | 3,828 |
| latent N=3  | 900 | 9,065 | 18,878 |

**So "why so many clauses" has two different answers depending on the program:**

* **`carry` blows up through the sum/product relations (type 3).** The
  clause `[Σ_{i+j=k} A_i B_j == …]` enumerates every joint assignment of the `2 m_k` input
  digits at position `k`, i.e. `10^(2 m_k)`. The middle position has `m_k = N` terms, so
  this is `10^(2N)` — 10⁴ at N=2, **10⁶ at N=3** — and `carry` folds the carry in too,
  adding a `× 2|C_in|` factor (hence 184k at N=2).

* **`latent` never has a wide relation** — its biggest is `P_ij = A_i·B_j` at 100
  clauses, because it only ever multiplies **two** digits at a time and chains the sums
  pairwise. Its growth is instead dominated by **AMO (type 2)**: it has `~N²` partial
  products and several running sums, each a large-domain latent, and AMO is quadratic in
  the domain. At N=3, AMO (57k) already exceeds all its relation clauses (29k). That's a
  gentle `O(N² · d²)` growth, which is why `latent`'s clause count *shrinks* going
  carry→latent at N=2 (184k → 18k) and stays five-figure at N=3 where `carry` cannot be
  built at all.

This is the CNF face of the same tradeoff as the tensors: spreading a wide constraint into
binary steps trades one exponential object for many small ones.

### Domain pruning

`P_ij` attains only **37** of the 82 values in `[0,81]` (not every integer is a product of
two digits). Since AMO is quadratic in the domain size, each latent is grounded over its
*reachable* values only (`s1_2`: 134 not 163). Shared with the tensor programs via
[`domains.py`](domains.py); leaves the distribution over `Y` unchanged (unreachable values
have no support) but shrinks the CNF substantially.

### Literal map (connecting to the MNIST probabilities)

`MulCNFSpec.lit(name, value)` and `var_slice(name)` expose the encoding. Input digits are
laid out **first and contiguously** (`a_0..a_{N-1}, b_0..b_{N-1}`, 10 literals each), so
`build_log_lit_probs` mirrors `experiments/visudo/completion/main_sddaco.py`:

* input digits `a_i`/`b_j` → the MNIST network softmax on the positive literals,
* output digits `y_k` → one-hot evidence (conditional WMC), or weight 1 to *read off* the marginal,
* every latent (`p`/`s`/`c`) → weight 1 on both polarities, i.e. marginalized,
* **negative literals → weight 1**, so a model weighs exactly `prod_v p_v(value_v)` — the
  same WMC as the tensor programs (same convention as `experiments/mnistadd/cnf.py`).

Weights need not be normalized for WMC; with the exactly-one constraint a marginalized
latent contributes exactly 1.

## Sizes

| N | program | CNF vars | CNF clauses | max clause len |
|---|---|---|---|---|
| 1 | carry  | **49**  | 430     | 10  |
| 1 | latent | 86      | 1,071   | 37  |
| 2 | carry  | **117** | **184,415** | 18 |
| 2 | latent | 399     | 17,782  | 134 |
| 3 | carry  | — | ~36M — **cannot be built** | — |
| 3 | latent | 1,153   | 85,901  | 215 |

`carry` cannot reach `N=3`: its middle carry clause needs `2 · 10^6 · 18 ≈ 36M` clauses.
Same wall as the `carry` *tensor* program (its 4.9e9 dense middle factor), for the same
reason — inlining `z_k` makes the relation exponential in the number of terms.

## Compilation results

Measured on the DIMACS files above. SDD via `pysdd` (balanced vtree over the solved
variable order, see below); d-DNNF and model counting via `baselines/d4`.

| N | program | d4 `-mc` | d4 time | d-DNNF nodes | SDD time | **SDD size** |
|---|---|---|---|---|---|---|
| 1 | carry  | 100 ✓ | 0.003 s | 316 | 0.04 s | **1,616** |
| 1 | latent | 100 ✓ | 0.007 s | 313 | 0.08 s | 2,501 |
| 2 | carry  | 10000 ✓ | **50.2 s** | 39,154 | 48.5 s | **33,060** |
| 2 | latent | 10000 ✓ | **3.4 s** | 40,757 | 23.2 s | 112,022 |
| 3 | latent | timeout (>100 s) | — | — | timeout (>900 s) | — |

`d4 -mc` returning exactly `10^(2N)` is the primary correctness check — see *Validation*.
SDD here uses the **sequential** strategy (fold clauses one at a time); `SddACO`'s
bottom-up pairwise tree is far slower on this family (~24 s for a single late conjunction
at N=1).

### The tradeoff is not one-sided

* **N=1: `carry` wins outright** — fewest variables, smallest SDD (1,616 vs 2,501),
  fastest. No position has more than one term, so the extra latents buy nothing.
* **N=2: it depends what you are optimising.**
  * *Compilation cost* → **`latent`**, decisively: d4 3.4 s vs 50.2 s (15x). Clause count
    dominates, and `latent` has the fewest (it never enumerates a wide relation).
  * *Compiled artefact size* → **`carry`**, decisively: SDD 33,060 vs 112,022 (3.4x
    smaller). Since artefact size sets the **inference** cost during training, `carry`
    gives the cheaper forward pass despite the costlier compile.
  * The d-DNNFs are near-identical (39,154 vs 40,757), so both encode a comparably complex
    function; `carry` is just far more expensive to *reach*.
* **N=3: only `latent` is representable**, and it has not compiled within the
  budget (SDD times out >900 s; d4 `-mc` exceeds 100 s). So on this hardware,
  full knowledge compilation does not reach N=3 — the same ceiling the tensor route hits.

### The vtree/variable order is decisive

Compiling the `latent` `N=2` CNF with a *balanced vtree over the declaration order* had
not finished after **22 minutes** (SDD size already >220k). Ordering the variables so each
relation's variables stay adjacent compiles the same CNF in **~23 s** — a ~60x speedup:

```
y0, p0_0, b0, a0, p1_0, p0_1, c0, b1, a1, s1_2, y1, c1, p1_1, y2, c2, y3
```

`solved_literal_order_for(cnf, program)` derives this from the constraint hypergraph
(`scopes_for`) using the same `apricot.ordering.solve` used for the TT variable order.
**Locality decides the size of the compiled representation in both formalisms** — the
identical lesson to the TT `var_order` in [`README.md`](README.md). d4 is much less
sensitive, needing no ordering hints.

## Validation

`tests/test_mnistmul_cnf.py` (22 tests, all passing) checks, in increasing strength:

1. **Structure** — the literal map is a bijection onto `1..nb_vars`; exactly-one (ALO +
   every pairwise AMO) is present for every variable; the input block is contiguous and
   first, as `build_log_lit_probs` assumes.
2. **Soundness** — for every (sampled) input pair, the true assignment satisfies *every*
   clause, all values lie inside the pruned domains, and the output digits reconstruct
   `A * B`.
3. **Completeness/uniqueness** — the model count is exactly `10^(2N)`. This is the key
   check: it proves simultaneously that every input pair extends to a model (soundness)
   and that there are **no spurious models** (completeness, i.e. the at-most-one
   constraints are doing their job). Confirmed independently by **two** compilers —
   `pysdd` and `d4` — for every program at `N=1,2`.
4. **Semantics** — the WMC marginals over each output digit match the exact
   variable-elimination marginals of the `latent` tensor program, and are one-hot at
   the true product digits for confident inputs.
5. **Weights** — latents receive weight 1 on both polarities (marginalized); input
   literals reproduce the network softmax on the positive literals.

## Relation to the tensor (APRICOT) results

Both formalisms hit a wall on the same structure, and the programs interpolate the
same way in each:

| | tensor (TT) | CNF |
|---|---|---|
| `carry` | few factors (`K = 2N`), but a dense middle factor `10^(2N)` — **unbuildable at N>=3** | few variables, but `10^(2 m_k)` clauses in the carry relation — **unbuildable at N>=3** |
| `latent` | small factors, but `K ~ N^2+2N`, and an exact TT product needs rank `~r^K` — **rank-starved at N>=2** | binary relations, most compact CNF — but AMO grows `O(N² d²)` |

The recurring quantity is how many input digits a single constraint must span. Inlining
`z_k` (or `S_k = ΣA·B`) makes one object exponential (a dense TT factor, or an exponential
clause family); the `P_ij` decomposition keeps every object small but multiplies how many
objects must be combined (TT factors to multiply, or CNF variables to eliminate / AMO
clauses).
