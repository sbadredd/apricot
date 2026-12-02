r"""NeSy training on **resampled real-crop scenes**, one independent encoder per ``m``.

Every ``(method, m)`` cell is its own run with its own encoder, made possible by
``ClevrResampledScenes`` (unlimited scenes at any ``m``, constant perception difficulty),
so rows are directly comparable and ``m`` can run past the rendered dataset's 10-object
limit.

``--method supervised`` is the perception ceiling. Every method additionally reports
``readout_acc``: the label obtained by pushing the encoder's argmax keys through the
exact program semantics. For the supervised run that number *is* the measured output
ceiling at this ``m`` (it accounts for perception errors that cancel in the label,
which the closed-form ``p^m`` reference does not).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from experiments.clevr.clevr_hans_data import (
    ATTR_VALUES,
    KEY_ATTRS,
    ClevrResampledScenes,
)
from experiments.clevr.methods import (
    EPS,
    CropEncoder,
    make_apricot,
    make_fuzzy,
    make_sdd,
    permuted_concept_acc,
)


def argmax_random_ties(log_p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Argmax over the last dim, breaking exact ties uniformly at random.

    Plain argmax breaks ties by picking the first index, so a method whose predicted
    count distribution is *exactly uniform* (fuzzy on countdiff: the count clause
    contains nothing observed) would always predict the impossible count 0 and score
    exactly 0.000 instead of its true chance level 1/(m+1). Trained predictors are
    never exactly tied, so this is identical to argmax for them.
    """
    mx = log_p.max(-1, keepdim=True).values
    tied = (log_p >= mx - eps).float()
    return torch.multinomial(tied, 1).squeeze(-1)


def readout(pred_keys: torch.Tensor, m: int, program: str) -> torch.Tensor:
    """Exact symbolic label from hard key predictions, ``(B, m) -> (B,)``."""
    n_distinct = torch.tensor([int(torch.unique(r).numel()) for r in pred_keys],
                              device=pred_keys.device)
    return n_distinct if program == "countdiff" else (n_distinct == m).long()


def run_epoch(loader, model, log_p_fn, loss_fn, device, D, m, program,
              optimizer, train: bool, supervised: bool):
    confusion = torch.zeros(D, D, device=device)
    # Per-class hit/total counts for balanced output accuracy (mean per-class recall):
    # unlike plain accuracy it cannot be inflated by predicting the majority label, so
    # it stays comparable across m even where the natural label distribution is skewed
    # (m=2: 93% of scenes are "all different").
    n_classes = 2 if program == "diff" else m + 1
    y_hits = torch.zeros(n_classes, device=device)
    y_tot = torch.zeros(n_classes, device=device)
    cum = defaultdict(list)
    for crops, target in loader:
        crops = crops.to(device)
        y, keys = target["y"].to(device), target["keys"].to(device)
        if train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(train):
            probs = model(crops)
            log_p = None
            if supervised:
                loss = F.nll_loss(probs.clamp(min=EPS).log().reshape(-1, D),
                                  keys.reshape(-1))
            elif loss_fn is not None and train:
                loss = loss_fn(probs, y)  # sdd: one conditional circuit pass
            else:
                log_p = log_p_fn(probs)
                loss = F.nll_loss(log_p, y)
            if train:
                loss.backward()
                for p in model.parameters():
                    if p.grad is not None:
                        torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        with torch.no_grad():
            pred = probs.argmax(-1)
            ones = torch.ones(pred.numel(), device=device)
            confusion.index_put_((keys.reshape(-1), pred.reshape(-1)), ones,
                                 accumulate=True)
            cum["loss"].append(float(loss))
            cum["readout_acc"].append(
                float((readout(pred, m, program) == y).float().mean()))
            if log_p is not None:
                pred_y = argmax_random_ties(log_p)
                cum["output_acc"].append(float((pred_y == y).float().mean()))
                ones = torch.ones_like(y, dtype=torch.float)
                y_tot.index_put_((y,), ones, accumulate=True)
                y_hits.index_put_((y,), (pred_y == y).float(), accumulate=True)
    out = {k: sum(v) / max(len(v), 1) for k, v in cum.items()}
    out["concept_acc"] = permuted_concept_acc(confusion)
    seen = y_tot > 0
    if bool(seen.any()):
        out["balanced_output_acc"] = float((y_hits[seen] / y_tot[seen]).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", required=True,
                    choices=["fuzzy", "sdd", "apricot", "supervised"])
    ap.add_argument("--program", default="countdiff", choices=["countdiff", "diff"])
    ap.add_argument("--key-attrs", default=None,
                    help="comma-separated CLEVR attributes forming the key; default "
                         "shape,material,size (D=12). `shape,colour` gives D=24.")
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--rmax", type=int, default=512)
    ap.add_argument("--n-train", type=int, default=10_000)
    ap.add_argument("--n-test", type=int, default=2_000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-schedule", default="cosine", choices=["none", "cosine"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0,
                    help="seeds the resampled scenes only; keep fixed across runs")
    ap.add_argument("--key-dist", default="natural",
                    choices=["natural", "balanced", "mixed"],
                    help="countdiff key sampling (see ClevrResampledScenes)")
    ap.add_argument("--balanced-frac", type=float, default=0.3)
    ap.add_argument("--sdd-budget-s", type=float, default=1800.0)
    ap.add_argument("--contraction", default="ve", choices=["tree", "ve", "ordered"],
                    help="apricot only: merge schedule (see apricot/ve.py)")
    ap.add_argument("--max-elim-gib", type=float, default=12.0,
                    help="apricot only: largest exact product (GiB) formed before rounding")
    ap.add_argument("--compile-device", default=None,
                    help="apricot only: compile here (e.g. cpu), train on --device")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    attrs = args.key_attrs.split(",") if args.key_attrs else KEY_ATTRS
    D = 1
    for a in attrs:
        D *= len(ATTR_VALUES[a])

    mk = dict(attrs=attrs, program=args.program, n_scenes=args.n_train,
              seed=args.data_seed, key_dist=args.key_dist,
              balanced_frac=args.balanced_frac)
    train_dl = DataLoader(ClevrResampledScenes("train", args.m, **mk),
                          args.batch_size, shuffle=True)
    mk["n_scenes"] = args.n_test
    test_ds = ClevrResampledScenes("test", args.m, **mk)
    test_dl = DataLoader(test_ds, args.batch_size, shuffle=False)
    counts = defaultdict(int)
    for _, tgt in test_ds:
        counts[int(tgt["y"])] += 1
    majority = max(counts.values()) / max(sum(counts.values()), 1)
    print(f"program={args.program} D={D} m={args.m} method={args.method} "
          f"n_train={args.n_train} majority={majority:.4f}", flush=True)

    log_p_fn, loss_fn, compile_s = None, None, None
    t0 = time.time()
    if args.method == "apricot":
        log_p_fn, _ = make_apricot(args.m, [D], args.program, device, args.rmax,
                                seed=args.seed, compile_device=args.compile_device,
                                contraction=args.contraction,
                                max_elim_gib=args.max_elim_gib)
    elif args.method == "sdd":
        log_p_fn, _, loss_fn = make_sdd(args.m, [D], args.program, device,
                                        budget_s=args.sdd_budget_s)
    elif args.method == "fuzzy":
        log_p_fn, _ = make_fuzzy(args.m, [D], args.program, device)
    if args.method != "supervised":
        compile_s = time.time() - t0
        torch.cuda.empty_cache()
        print(f"compiled in {compile_s:.2f}s", flush=True)

    model = CropEncoder(D).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
             if args.lr_schedule == "cosine" else None)
    sup = args.method == "supervised"
    history = []
    for epoch in range(args.epochs):
        tr = run_epoch(train_dl, model, log_p_fn, loss_fn, device, D, args.m,
                       args.program, optimizer, True, sup)
        te = run_epoch(test_dl, model, log_p_fn, None, device, D, args.m,
                       args.program, optimizer, False, sup)
        if sched is not None:
            sched.step()
        history.append({"epoch": epoch, "train": tr, "test": te})
        print(f"epoch {epoch:3d}  loss {tr['loss']:.4f}  "
              f"test concept {te['concept_acc']:.4f}  "
              f"output {te.get('output_acc', float('nan')):.4f}  "
              f"readout {te['readout_acc']:.4f}", flush=True)
        if args.out:
            with open(args.out, "w") as fh:
                json.dump({"D": D, "majority": majority, "compile_s": compile_s,
                           "args": vars(args), "history": history}, fh, indent=1)


if __name__ == "__main__":
    main()
