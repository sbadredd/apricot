"""The three inference layers compared on CLEVR, plus the shared crop encoder.

The methods differ **only** in how $p(Y \\mid \\text{scene})$ is obtained from the
network's per-object key distributions; the perception module, the data, the optimizer and
every reported metric are identical.

* ``fuzzy``   — product of per-clause WMCs (independence reduction); for ``countdiff`` it is
  evaluated once per candidate $Y$ and renormalised.
* ``sdd``     — the CNF compiled to one SDD, evaluated with klay in the log semiring. Exact.
* ``apricot`` — the tensor program compiled to a rounded TT. Approximate.

Concept accuracy is measured **up to a permutation of the key space**: both programs are
invariant under relabelling, so the metric accumulates a confusion matrix over the whole
eval set and solves a Hungarian assignment before scoring.
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from symtt.inner_products import prebroadcast_for_inner, weighted_inner, weighted_inner_loss

from experiments.clevr.bench_compile import compile_apricot
from experiments.clevr.cnf import build_cnf, literal_order
from experiments.clevr.programs import (
    build_named_probs,
    fuzzy_log_wmc,
    get_factors,
    key_domain,
    y_varname,
)

EPS = 1e-12


# ---------------------------------------------------------------------------
# perception
# ---------------------------------------------------------------------------
class CropEncoder(torch.nn.Module):
    """Small CNN over a 32x32 object crop -> softmax over the ``D`` keys.

    ``arch="gap"`` global-average-pools before the head; ``arch="flat"`` keeps the 4x4
    spatial map. GAP is translation invariant, which is exactly the wrong prior here — the
    key includes *shape*, and averaging the last feature map over space throws away the
    structure that distinguishes a cube from a sphere. ``flat`` is the default for that
    reason. BatchNorm is on in both: without it this net needs several times more epochs,
    which matters when the supervising signal is a single scene-level count.
    """

    def __init__(self, D: int, width: int = 32, arch: str = "flat"):
        super().__init__()
        def block(a, b):
            return [torch.nn.Conv2d(a, b, 3, padding=1), torch.nn.BatchNorm2d(b),
                    torch.nn.ReLU(), torch.nn.MaxPool2d(2)]
        layers = block(3, width) + block(width, 2 * width) + block(2 * width, 4 * width)
        self.arch = arch
        if arch == "gap":
            layers.append(torch.nn.AdaptiveAvgPool2d(1))
            feat = 4 * width
        else:
            feat = 4 * width * 4 * 4  # 32 -> 16 -> 8 -> 4
        self.body = torch.nn.Sequential(*layers)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(feat, 256), torch.nn.ReLU(), torch.nn.Linear(256, D))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, m, 3, 32, 32)`` -> ``(B, m, D)`` softmax."""
        B, m = x.shape[:2]
        h = self.body(x.reshape(B * m, *x.shape[2:])).flatten(1)
        return self.head(h).softmax(-1).reshape(B, m, -1)


# ---------------------------------------------------------------------------
# the three inference layers: each returns log p(Y | scene), shape (B, n_classes)
# ---------------------------------------------------------------------------
def _binary_head(log_p1: torch.Tensor) -> torch.Tensor:
    r"""``(B, 2)`` log-probs for ``diff``, given $\log p(Y{=}1)$.

    ``diff`` has no $Y$ variable — the WMC *is* $p(Y{=}1)$ — so the negative class needs
    $\log(1-p)$. ``log1p`` on the exponentiated log-WMC is the stable way to write it; the
    clamp keeps $1-p$ strictly positive so the gradient stays finite as $p \to 1$.
    """
    log_p1 = log_p1.clamp(max=-1e-6)
    log_p0 = torch.log1p(-log_p1.exp().clamp(max=1.0 - 1e-7))
    return torch.stack([log_p0, log_p1], dim=-1)


def make_fuzzy(m, attrs, program, device):
    factors = [f.to(device) for f in get_factors(m, attrs, program)]
    n_classes = 2 if program == "diff" else m + 1

    def log_p(probs: torch.Tensor) -> torch.Tensor:
        named = build_named_probs([probs], m, attrs, program)
        if program == "diff":
            lp1 = fuzzy_log_wmc(factors, named).clamp(max=0.0)  # (B,)
            return _binary_head(lp1)
        scores = []
        for t in range(n_classes):
            pinned = dict(named)
            oh = torch.zeros_like(named[y_varname()])
            oh[:, t] = 1.0
            pinned[y_varname()] = oh
            scores.append(fuzzy_log_wmc(factors, pinned))
        return torch.log_softmax(torch.stack(scores, dim=-1), dim=-1)

    return log_p, None


def make_apricot(m, attrs, program, device, rmax, seed=0, compile_device=None,
              contraction="ve", max_elim_gib=12.0):
    # compile_device="cpu" trades compile wall-clock for host RAM: ranks whose compile
    # peak exceeds the GPU (diff m=16 needs ~25 GiB at r>=320 vs the A10G's 22) can
    # still be built in the 186 GB host and moved over for training.
    _, mod, secs = compile_apricot(m, attrs, program,
                                torch.device(compile_device or device), rmax, seed=seed,
                                contraction=contraction, max_elim_gib=max_elim_gib)
    if compile_device is not None:
        mod.tt_factors = [f.to(device) for f in mod.tt_factors]
    prepared, order = prebroadcast_for_inner(mod.tt_factors, mod.var_order)

    def log_p(probs: torch.Tensor) -> torch.Tensor:
        named = build_named_probs([probs], m, attrs, program)
        if program == "diff":
            mant, scale = weighted_inner_loss(prepared, named, order, skip_broadcast=True)
            return _binary_head(mant.clamp(min=EPS).log() + scale)
        mant, scale = weighted_inner(
            prepared, named, order, keep_names=[y_varname()], skip_broadcast=True
        )  # both (B, m+1): the scale is per-kept-value, not per-batch
        return torch.log_softmax(mant.clamp(min=EPS).log() + scale, dim=-1)

    return log_p, secs


def make_sdd_loss(spec, module, m, program, n_classes, lit_weights):
    r"""Conditional log-WMC loss: **one** circuit pass per batch instead of $m{+}1$.

    With the exactly-one constraints and normalised inputs, $\sum_y \mathrm{WMC}(Y{=}y) = 1$,
    so $-\log \mathrm{WMC}(Y{=}y^\star)$ *is* the negative log-likelihood — no renormalising
    pass over the other classes is needed. This is what ``mnistadd/main_sddaco.py`` does, and
    it matters here: scoring every class separately made an SDD training epoch ~7x more
    expensive than it needs to be at $m{=}6$, which would have shown up as a spurious
    "SDD is slow to train" result.
    """
    # `diff` has no Y variable at all -- the WMC *is* p(Y=1) -- so the slice must be
    # resolved only on the `countdiff` path, not eagerly.
    lo, hi = spec.var_slice(y_varname()) if program != "diff" else (0, 0)

    def loss_fn(probs: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        lt, lf = lit_weights(probs)
        if program == "diff":
            return F.nll_loss(_binary_head(module(lt, lf).sum(-1)), y)
        mask = torch.full((probs.shape[0], hi - lo), -30.0, device=probs.device)
        mask.scatter_(1, y.unsqueeze(1), 0.0)  # pin Y to the observed count
        lt = lt.clone()
        lt[:, lo:hi] = mask
        return -(module(lt, lf).sum(-1)).mean()

    return loss_fn


def make_sdd(m, attrs, program, device, budget_s=1800.0):
    import klay
    from pysdd.sdd import SddManager, Vtree

    spec = build_cnf(m, attrs, program, "object_major")
    t0 = time.time()
    vtree = Vtree(var_count=spec.nb_vars, var_order=literal_order(spec), vtree_type="balanced")
    mgr = SddManager.from_vtree(vtree)
    mgr.auto_gc_and_minimize_off()
    node = mgr.true()
    for i, clause in enumerate(spec.clauses):
        disj = mgr.false()
        for x in clause:
            disj = disj | mgr.literal(x)
        node = node & disj
        if time.time() - t0 > budget_s:
            raise TimeoutError(f"SDD exceeded {budget_s}s at clause {i + 1}/{len(spec.clauses)}")
    secs = time.time() - t0
    circuit = klay.Circuit()
    # klay's add_sdd round-trips through a hardcoded "tmp.sdd" in the *current working
    # directory*, so two concurrent sdd compiles in one cwd corrupt each other's file
    # (measured: parallel queue workers -> "Unknown node type"). Give each compile a
    # private temp dir for the duration of the call.
    import os
    import tempfile
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as td:
        os.chdir(td)
        try:
            circuit.add_sdd(node)
        finally:
            os.chdir(cwd)
    # klay's module is single-example; vmap makes it batched (as in mnistadd).
    module = torch.vmap(circuit.to_torch_module(semiring="log").to(device))
    key_domain(attrs)
    n_classes = 2 if program == "diff" else m + 1

    def _lit_weights(probs: torch.Tensor):
        """Log-weights per literal. Negative literals keep weight 1 (see ``cnf.py``)."""
        B = probs.shape[0]
        lt = torch.zeros(B, spec.nb_vars, device=probs.device)
        for i in range(m):
            lo, hi = spec.var_slice(f"x0_{i}")
            lt[:, lo:hi] = probs[:, i, :].clamp(min=EPS).log()
        return lt, torch.zeros_like(lt)

    def log_p(probs: torch.Tensor) -> torch.Tensor:
        lt, lf = _lit_weights(probs)
        if program == "diff":
            return _binary_head(module(lt, lf).sum(-1))
        # Condition on each candidate Y and renormalise. One circuit pass per class rather
        # than the single-pass autograd identity main_apricot uses, because that identity
        # yields the marginal *detached* from `probs` and we need the loss to backprop.
        lo, hi = spec.var_slice(y_varname())
        scores = []
        for t in range(n_classes):
            lt_t = lt.clone()
            lt_t[:, lo:hi] = -30.0  # log 0, but finite so the gradient stays defined
            lt_t[:, lo + t] = 0.0
            scores.append(module(lt_t, lf).sum(-1))
        return torch.log_softmax(torch.stack(scores, dim=-1), dim=-1)

    return log_p, secs, make_sdd_loss(spec, module, m, program, n_classes, _lit_weights)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def permuted_concept_acc(confusion: torch.Tensor) -> float:
    """Best per-key accuracy over all relabellings, via Hungarian assignment."""
    c = confusion.cpu().numpy()
    row, col = linear_sum_assignment(-c)
    return float(c[row, col].sum() / max(c.sum(), 1))
