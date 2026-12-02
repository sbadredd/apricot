"""Per-round tracking of a TreeMultiplier run (feeds the Pareto plots).

After every multiplication round the recorder appends an entry to a JSON tracker:
factor counts, round compilation time, total parameters, and two quality metrics computed
on the current factor list:

- ``global_fuzzy_mc``: model-count estimate (:func:`apricot.fuzzy.xfuzzy_mc`).
- ``global_ap`` / ``global_pr_auc``: how well the product of the current factors ranks
  known models above known non-models (only when ``models`` / ``non_models`` are given).

With ``record_fuzzy``, a second tracker records the fuzzy baseline (no multiplication at
all: the initial factors under the independence assumption) on the same schedule.
"""

from __future__ import annotations

import json
import logging
from functools import reduce
from operator import mul
from typing import Callable, Optional

import torch
from symtt.base import batch_indexed_hadamard
from symtt.symbolic import SymTT, broadcast_factors

from apricot.fuzzy import batch_prod_eval, xfuzzy_mc

logger = logging.getLogger(__name__)

PairedMatcher = Callable[[list[SymTT], list[str]], list[list[SymTT]]]


def ranking_metrics(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> tuple[float, float]:
    """Average precision and PR-AUC of positive (model) vs negative (non-model) scores."""
    scores = torch.cat([pos_scores.flatten(), neg_scores.flatten()])
    labels = torch.cat([torch.ones(pos_scores.numel()), torch.zeros(neg_scores.numel())])
    sorted_labels = labels[scores.argsort(descending=True)]

    tp_cumsum = sorted_labels.cumsum(0)
    n_retrieved = torch.arange(1, len(sorted_labels) + 1, dtype=torch.float)
    precision = tp_cumsum / n_retrieved
    recall = tp_cumsum / pos_scores.numel()

    # AP: precision averaged at each positive.
    ap = (precision * (sorted_labels == 1)).sum().item() / max(pos_scores.numel(), 1)
    # PR-AUC: area under the P-R curve, starting from (recall=0, precision=1).
    recall0 = torch.cat([torch.zeros(1), recall])
    precision1 = torch.cat([torch.ones(1), precision])
    pr_auc = ((recall0[1:] - recall0[:-1]) * precision1[1:]).sum().item()
    return ap, pr_auc


class MultiplicationRecorder:
    """Records per-round statistics of a TreeMultiplier run.

    TreeMultiplier calls :meth:`on_start` once at the beginning of ``__call__`` and
    :meth:`on_round` after each multiplication round.
    """

    def __init__(
        self,
        record_fuzzy: bool = False,
        record_global_metrics: bool = True,
        models: Optional[list[dict[str, int]]] = None,
        non_models: Optional[list[dict[str, int]]] = None,
        tracker_path: Optional[str] = None,
        fuzzy_tracker_path: Optional[str] = None,
    ):
        self.record_fuzzy = record_fuzzy
        self.record_global_metrics = record_global_metrics
        self.models = models
        self.non_models = non_models
        self.tracker_path = tracker_path
        self.fuzzy_tracker_path = fuzzy_tracker_path

        self._device: Optional[torch.device] = None
        self._paired_matcher: Optional[PairedMatcher] = None
        self._round = 0
        self._tracker: dict = {"hyperparameters": {}, "rounds": []}
        self._fuzzy_tracker: dict = {"hyperparameters": {}, "rounds": []}
        self._fuzzy_round_stats: dict = {}

    # ------------------------------------------------------------------ hooks

    def on_start(
        self,
        sym_tts: list[SymTT],
        var_order: list[str],
        hyperparameters: dict,
        initial_compilation_time: float,
        global_mc: Optional[float],
        device: Optional[torch.device],
        paired_matcher: PairedMatcher,
    ) -> None:
        """Initialize per-run state and record the initial round."""
        self._paired_matcher = paired_matcher
        self._device = device

        hyper = dict(hyperparameters)
        hyper["n_initial_factors"] = len(sym_tts)
        self._tracker = {"hyperparameters": dict(hyper), "rounds": [], "global_mc": global_mc}
        self._fuzzy_tracker = {"hyperparameters": {**hyper, "method": "fuzzy"}, "rounds": []}
        self._round = 0

        if self.record_fuzzy:
            # The fuzzy baseline never changes: compute its metrics once, on the initial
            # factors taken independently.
            logger.info("Computing fuzzy-baseline metrics...")
            self._fuzzy_round_stats = dict(
                global_fuzzy_mc=_independent_mc(sym_tts),
                total_num_params=_num_params(sym_tts),
                global_model_value=self._global_model_value(
                    sym_tts, var_order, exact_paired=False
                ),
            )

        tags = [str(i) for i in range(len(sym_tts))]
        errors = [
            float(f.desc.split("Approximation with error ")[1])
            for f in sym_tts
            if f.desc is not None and f.desc.startswith("Approximation with error")
        ]
        self._record("initial", None, tags, len(sym_tts), sym_tts, var_order, 0,
                     errors or None, initial_compilation_time)

    def on_round(
        self,
        round_type: str,
        method: str,
        new_sym_tts: list[SymTT],
        merged_results: list[tuple[SymTT, str]],
        n_factors_in: int,
        n_matches: int,
        relative_errors: Optional[list[float]],
        round_compilation_time: float,
        var_order: list[str],
    ) -> None:
        """Append a round entry to the trackers."""
        if not merged_results:
            return
        tags = [tag for _, tag in merged_results]
        logger.info(
            f"Recording round {self._round} of method {method} with {len(new_sym_tts)} factors..."
        )
        self._record(round_type, method, tags, n_factors_in, new_sym_tts, var_order, n_matches,
                     relative_errors, round_compilation_time)

    # ----------------------------------------------------------------- saving

    def save_tracker(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self._tracker, f, indent=2)
        logger.info(f"Saved multiplication tracker to {path}")

    def save_fuzzy_tracker(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self._fuzzy_tracker, f, indent=2)
        logger.info(f"Saved fuzzy-baseline tracker to {path}")

    # -------------------------------------------------------------- internals

    def _record(
        self,
        round_type: str,
        method: Optional[str],
        tags: list[str],
        n_factors_in: int,
        sym_tts: list[SymTT],
        var_order: list[str],
        n_matches: int,
        relative_errors: Optional[list[float]],
        round_compilation_time: float,
    ) -> None:
        if self.record_global_metrics:
            logger.info("Computing global fuzzy MC estimate...")
            mc = xfuzzy_mc(sym_tts, var_order, self._paired_matcher, device=self._device)
            model_value = self._global_model_value(sym_tts, var_order, exact_paired=True)
        else:
            mc, model_value = None, None

        common = dict(
            round_type=round_type,
            tags=tags,
            n_factors_in=n_factors_in,
            n_factors_out=len(sym_tts),
            n_matches=n_matches,
            relative_errors=relative_errors,
        )
        self._tracker["rounds"].append(
            self._round_entry(
                method=method,
                global_fuzzy_mc=mc,
                total_num_params=_num_params(sym_tts),
                round_compilation_time=round_compilation_time,
                global_model_value=model_value,
                **common,
            )
        )
        if self.record_fuzzy:
            self._fuzzy_tracker["rounds"].append(
                self._round_entry(
                    method="fuzzy",
                    # the fuzzy baseline only pays the initial compilation
                    round_compilation_time=(
                        round_compilation_time if round_type == "initial" else 0.0
                    ),
                    **self._fuzzy_round_stats,
                    **common,
                )
            )
        self._round += 1

        if self.tracker_path is not None:
            self.save_tracker(self.tracker_path)
        if self.fuzzy_tracker_path is not None and self.record_fuzzy:
            self.save_fuzzy_tracker(self.fuzzy_tracker_path)

    def _round_entry(
        self,
        round_type: str,
        method: Optional[str],
        tags: list[str],
        n_factors_in: int,
        n_factors_out: int,
        n_matches: int,
        relative_errors: Optional[list[float]],
        global_fuzzy_mc: Optional[float],
        total_num_params: int,
        round_compilation_time: float,
        global_model_value: Optional[dict[str, float]],
    ) -> dict:
        mv = global_model_value or {}
        if global_fuzzy_mc is not None:
            logger.info(
                f"Round {self._round} ({round_type}, {method or 'default'}): "
                f"global fuzzy MC estimate = {global_fuzzy_mc:.6e}"
            )
        if "ap" in mv:
            logger.info(
                f"Round {self._round} ({round_type}, {method or 'default'}): "
                f"AP = {mv['ap']:.4f}, PR AUC = {mv['pr_auc']:.4f}"
            )
        errs = relative_errors or []
        return {
            "round": self._round,
            "round_type": round_type,
            "n_factors_in": n_factors_in,
            "n_factors_out": n_factors_out,
            "n_matches": n_matches,
            "method": method,
            "global_fuzzy_mc": global_fuzzy_mc,
            "total_num_params": total_num_params,
            "round_compilation_time": round_compilation_time,
            "global_model_value_avg": mv.get("avg"),
            "global_model_value_min": mv.get("min"),
            "global_model_value_max": mv.get("max"),
            "global_model_mse": mv.get("model_mse"),
            "global_non_model_value_avg": mv.get("non_model_avg"),
            "global_non_model_value_min": mv.get("non_model_min"),
            "global_non_model_value_max": mv.get("non_model_max"),
            "global_non_model_mse": mv.get("non_model_mse"),
            "global_combined_mse": mv.get("combined_mse"),
            "global_ap": mv.get("ap"),
            "global_pr_auc": mv.get("pr_auc"),
            "factors": [
                {"tag": tag, "relative_error": errs[i] if i < len(errs) else None}
                for i, tag in enumerate(tags)
            ],
        }

    def _eval_assignments(
        self,
        sym_tts: list[SymTT],
        var_order: list[str],
        assignments: list[dict[str, int]],
        exact_paired: bool,
        batch_size: int = 32,
    ) -> list[float]:
        """Value of the product of `sym_tts` at each assignment.

        With ``exact_paired``, factors in the same paired match are multiplied as TTs first
        (as :func:`xfuzzy_mc` does); otherwise each factor is evaluated on its own.
        """
        if not assignments:
            return []
        if not exact_paired:
            return batch_prod_eval(sym_tts, assignments, batch_size).tolist()
        assert self._paired_matcher is not None
        n = len(assignments)
        prods = torch.ones(n)
        for match in self._paired_matcher(sym_tts, var_order):
            if len(match) == 1:
                prods *= batch_prod_eval(match, assignments, batch_size)
                continue
            broadcasted = broadcast_factors(match, var_order)
            names = broadcasted[0].names
            device = broadcasted[0].device
            tts = [f.tt for f in broadcasted]
            for start in range(0, n, batch_size):
                batch = assignments[start : start + batch_size]
                indices = torch.tensor([[a[name] for name in names] for a in batch], device=device)
                prods[start : start + len(batch)] *= batch_indexed_hadamard(tts, indices).cpu()
        return prods.tolist()

    def _global_model_value(
        self, sym_tts: list[SymTT], var_order: list[str], exact_paired: bool
    ) -> Optional[dict[str, float]]:
        """Statistics of the factor product on known models (target 1) and non-models (0)."""
        if not self.models and not self.non_models:
            return None
        if self._device is not None:
            sym_tts = [s.to(self._device) for s in sym_tts]

        result: dict[str, float] = {}
        pos = neg = None
        if self.models:
            pos = torch.tensor(self._eval_assignments(sym_tts, var_order, self.models, exact_paired))
            result.update(
                avg=pos.mean().item(),
                min=pos.min().item(),
                max=pos.max().item(),
                model_mse=((pos - 1.0) ** 2).mean().item(),
            )
        if self.non_models:
            neg = torch.tensor(
                self._eval_assignments(sym_tts, var_order, self.non_models, exact_paired)
            )
            result.update(
                non_model_avg=neg.mean().item(),
                non_model_min=neg.min().item(),
                non_model_max=neg.max().item(),
                non_model_mse=(neg**2).mean().item(),
            )
        if pos is not None and neg is not None:
            result["combined_mse"] = torch.cat([(pos - 1.0) ** 2, neg**2]).mean().item()
            result["ap"], result["pr_auc"] = ranking_metrics(pos, neg)
        elif pos is not None:
            result["combined_mse"] = result["model_mse"]
        else:
            result["combined_mse"] = result["non_model_mse"]
        return result


def _num_params(sym_tts: list[SymTT]) -> int:
    return sum(f.tt.num_params() for f in sym_tts)


def _independent_mc(sym_tts: list[SymTT]) -> float:
    """MC estimate treating every factor as independent: n_worlds * prod_f (mc_f / |f|)."""
    var_dims = {n: d for f in sym_tts for n, d in f.named_dims.items()}
    estimate = float(reduce(mul, var_dims.values(), 1.0))
    for f in sym_tts:
        marg = f.marginalize()
        marg = marg.item() if isinstance(marg, torch.Tensor) else marg.marginalize().item()
        n_worlds_f = float(reduce(mul, f.tt.dims, 1.0))
        if n_worlds_f > 0:
            estimate *= marg / n_worlds_f
    return estimate
