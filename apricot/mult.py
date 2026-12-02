from __future__ import annotations

import logging
import math
import sys
import time
from functools import reduce
from operator import mul
from typing import Literal, Optional

import networkx as nx
import numpy as np
import torch
from symtt.base import TT, tt_inner
from symtt.ops import (
    hatt_iterative,
    hround,
    hround_eliminate,
    rsi,
    tci,
)
from symtt.symbolic import SymTensor, SymTT, broadcast_factors
from tqdm import tqdm

from apricot.fuzzy import xfuzzy_mc
from apricot.mult_recorder import MultiplicationRecorder
from apricot.ordering import cost_sigma
from apricot.ordering import solve as solve_ordering
from apricot.partitioning import partition_factors
from apricot.ve import ordered_contract, ve_contract
from apricot.wmc import tt_wmc

logger = logging.getLogger(__name__)

precision = torch.get_float32_matmul_precision()
if precision != "highest":
    logger.warning(f"Changing float32 matmul precision from {precision} to highest for APRICOT.")
    torch.set_float32_matmul_precision("highest")


class ProductAPRICOT(torch.nn.Module):
    def __init__(
        self,
        factors: list[SymTensor],
        multiplier: TreeMultiplier,
        keep_names: Optional[list[str]] = None,
        device: Optional[torch.device] = None,
        eps: float = 1e-10,
        rtol: Optional[float] = None,
        tt_svd_double: bool = False,
        reduce_to: int = 2,
        rmax: int = sys.maxsize,
        rmax_init: Optional[int] = None,
        rmax_exact: Optional[int] = None,
        seed: int = 0,
        initial_compilation_time: float = 0.0,
        eliminate_names: Optional[list[str]] = None,
        max_elim_gib: float = 12.0,
        var_order: Optional[list[str]] = None,
        contraction: Literal["tree", "ve", "ordered"] = "tree",
    ):
        """Tensor-train Approximate Compiler (TAC) for multiplying the given factors.

        Given a list of factors,
        (i) approximate them as TTs using TT-SVD,
        (ii) reduce them to `reduce_to` factors using a tree-like multiplication strategy,
        (iii) obtain the final (weighted) model count using the inner product of the resulting TTs.

        The model count is available at `ProductTAC.mc`.
        The forward pass implements the WMC.

        Args:
            factors (list[TensorFactor]): List of tensor factors to multiply.
            keep_names (Optional[list[str]], optional): List of names to keep in the result
                (i.e., not marginalized out). If None, marginalizes over all names.
            device (Optional[torch.device], optional): Device to use for the model.
                If None, uses the default device.
            compute_device (Optional[torch.device], optional): Device to use for SVD computations.
                If None, uses the same device as `device`.
            eps (float, optional): Relative error tolerance (0 to 1) for the TT-SVD.
            absolute_tolerance (float, optional): Absolute tolerance for the TT-SVD.
            rmax (Optional[int], optional): Optional maximum rank for the TT-SVD.
            final_rounding (bool, optional): Whether to perform final rounding on the TT factors.
            var_order (Optional[list[str]], optional): Explicit variable order for the TT
                mode layout. If None (default) it is solved for; pass it when the program's
                structure already dictates a good order (a superset of the program's
                variables is allowed, extra names are dropped).
        """
        super().__init__()
        t_init_start = time.monotonic()
        rmax_init = rmax if rmax_init is None else rmax_init
        rmax_exact = rmax if rmax_exact is None else rmax_exact
        factor_scopes = [f.names for f in factors]
        var_order_given = var_order is not None
        if var_order is not None:
            # A caller that knows the program's structure can hand us the order directly
            # (e.g. the chain order of MNISTAdd), skipping the solver entirely.
            vars_ = set(name for factor in factors for name in factor.names)
            missing = vars_ - set(var_order)
            assert not missing, f"var_order is missing variables: {sorted(missing)}"
            var_order = [n for n in var_order if n in vars_]
            logger.info(
                f"Using the caller-provided variable order "
                f"(insertion cost {cost_sigma(var_order, factor_scopes)})."
            )
        elif len(factors) > 1:
            vars_ = sorted(set(name for factor in factors for name in factor.names))
            msg = f"Solving ordering for {len(vars_)} variables..."
            logger.info(msg)
            var_order = solve_ordering(
                vars_,
                factor_scopes,
                use_spectral=True,
                use_greedy=False,
                use_local=False,
            )
            msg = (
                f"Solved order with insertion cost {cost_sigma(var_order, factor_scopes)}. "
                f"(Random order cost: {cost_sigma(list(vars_), factor_scopes)})"
            )
            logger.info(msg)
        else:
            var_order = factors[0].names
        if eliminate_names and var_order_given:
            # An explicit order is a directive: the caller who knows the program's
            # structure well enough to name the order also decides where the eliminated
            # variables sit. (MNISTAdd: the carries have to stay interleaved in the chain,
            # `a_i b_i y_i c_i`, or the front-move below inflates the ranks 4x and the
            # compile 100x — and there is nothing to protect, since the ranks are far
            # below `rmax` so no truncation ever happens.)
            logger.info(
                f"Keeping the caller's order for {len(eliminate_names)} eliminated "
                f"variable(s) (insertion cost {cost_sigma(var_order, factor_scopes)})."
            )
        elif eliminate_names:
            # Move the to-be-eliminated variables to the FRONT of the order, keeping the
            # solved relative order inside each group. During `hround_eliminate` only the
            # truncations *after* the eliminated mode act on the marginalised tensor;
            # bonds before it are still truncated against the un-marginalised product,
            # which is the wrong objective. Putting the variable at position 0 leaves no
            # such bond, which is what makes the bounded-memory path as accurate as the
            # exact one (measured on MNISTMul N=2: rel. error 3.4e-1 -> 0 for `s1`).
            # The trade-off is that this raises the solver's objective (`cost_sigma`, the
            # number of identity cores inserted when broadcasting factors to the common
            # order, i.e. how contiguous each factor's variables stay), and permuting a
            # factor's modes also changes its own TT-SVD ranks. Hence "constrained":
            # the solved relative order is kept inside each group.
            elim = set(eliminate_names)
            var_order = [n for n in var_order if n in elim] + [n for n in var_order if n not in elim]
            logger.info(
                f"Constrained order: {len([n for n in var_order if n in elim])} eliminated "
                f"variable(s) moved to the front. New insertion cost "
                f"{cost_sigma(var_order, factor_scopes)}."
            )
        # TT-SVD the factors
        factors = [f.permute_names(var_order, ignore_missing=True) for f in factors]
        tt_factors: list[SymTT] = []
        for f in tqdm(factors, desc="Computing TT-SVD of factors"):
            # try:
            #     fgpu = f.to(device)
            #     tt = fgpu.tt_svd(eps=eps, rmax=min(rmax, 1000), verbose=False)
            # except torch.OutOfMemoryError:
            #     tt = f.tt_svd(eps=eps, rmax=min(rmax, 1000), verbose=False)
            # tt_factors.append(tt.to(torch.device("cpu")))
            try:
                fgpu = f.to(device)
                symtt = fgpu.tt_svd(
                    eps=eps, rmax=rmax_init, verbose=False, rtol=rtol, double=tt_svd_double
                )
            except Exception:
                symtt = f.tt_svd(
                    eps=eps, rmax=rmax_init, verbose=False, rtol=rtol, double=tt_svd_double
                )
            tt_factors.append(symtt)

        f_marginals = [f.marginalize() for f in factors]
        ttf_marginals = [ttf.marginalize().item() for ttf in tt_factors]
        relative_errors = [
            abs(fm - ttfm) / (abs(fm) + eps) for fm, ttfm in zip(f_marginals, ttf_marginals)
        ]
        for ttf, err in zip(tt_factors, relative_errors):
            ttf.desc = f"Approximation with error {err:.3e}"
        logger.info(
            f"Computed TT-SVD of factors. Max ranks: {[max(f.tt.ranks) for f in tt_factors]}"
        )
        logger.info(f"Marginals before: {[m for m in f_marginals]}.")
        logger.info(f"Marginals after: {[f'{val:.3e}' for val in ttf_marginals]}.")
        logger.info(f"Relative errors: {[f'{val:.3e}' for val in relative_errors]}.")

        del factors
        if multiplier.offload_to_cpu:
            tt_factors = [f.to(torch.device("cpu")) for f in tt_factors]
        else:
            tt_factors = [f.to(device) for f in tt_factors]
        # --- eager variable elimination -------------------------------------
        # A latent that occurs in exactly two factors can be summed out as soon as those
        # two are multiplied (distributive law): it appears nowhere else, so nothing
        # downstream can depend on it. Doing it here — before the multiplication tree —
        # keeps the variable out of every subsequent rounding step, and shrinks the scope
        # of the result rather than growing it (contrast with dense pre-partitioning,
        # which merges factors while *keeping* all their variables).
        #
        # `marginalize` is exact and rank-non-increasing, so the only approximation is the
        # rounding of the (Hadamard) product, exactly as in a normal multiplication round.
        # Only names that are summed with uniform weight at read-out may be listed here.
        # `ve` subsumes this pass: it closes the same latents, but picks the order by cost
        # instead of taking `eliminate_names` as given, and keeps closing them mid-tree.
        if eliminate_names and contraction not in ("ve", "ordered"):
            for nm in eliminate_names:
                # Stop once `reduce_to` factors remain. Eliminating past that point buys
                # nothing: the leftover latents are read out with uniform weight, so the
                # final inner product sums them out anyway -- and that contraction is
                # exact and virtually free in rank, whereas merging two factors to reach
                # it costs a rounded product. Collapsing all the way to one factor at
                # MNISTMul N=3 turned a fitting compile into a 19 GiB OOM.
                if reduce_to is not None and len(tt_factors) <= reduce_to:
                    logger.info(
                        f"Stopping elimination at {len(tt_factors)} factors (reduce_to="
                        f"{reduce_to}); {nm!r} and any later names stay as TT modes and "
                        f"are marginalised by the final inner product."
                    )
                    break
                idxs = [i for i, t in enumerate(tt_factors) if nm in t.names]
                if len(idxs) != 2:
                    logger.info(
                        f"Skipping elimination of {nm!r}: occurs in {len(idxs)} factors (need 2)."
                    )
                    continue
                i, j = idxs
                # Prefer the EXACT Hadamard product, then sum `nm` out, then round.
                # Order matters: `marginalize` is exact *and* rank-reducing, so rounding
                # after it is nearly free, whereas rounding before it (e.g. via `hround`)
                # truncates while the latent mode is still open -- the very pathology
                # eager elimination exists to avoid. Measured on MNISTMul N=2, rounding
                # first costs 2-3 orders of magnitude of log-MC error.
                # The exact product's ranks multiply, so it can be too big to form; we
                # estimate its size from the two rank profiles (core k has shape
                # (rA_k*rB_k, n_k, rA_{k+1}*rB_{k+1})) and fall back to the bounded
                # `hround` only when the exact route does not fit the budget.
                # Run on `device` even when the factors are offloaded to CPU.
                x, y = broadcast_factors(
                    [tt_factors[i].to(device), tt_factors[j].to(device)], var_order
                )
                r_pair = (max(x.tt.ranks), max(y.tt.ranks))
                rx, ry, dims = x.tt.ranks, y.tt.ranks, x.tt.dims
                gib = sum(
                    (rx[k] * ry[k]) * dims[k] * (rx[k + 1] * ry[k + 1]) for k in range(len(dims))
                ) * 4 / 2**30
                if gib <= max_elim_gib:
                    prod = SymTT(x.tt * y.tt, x.names)
                    out = prod.marginalize(names=[nm]).round(eps=eps, rmax=rmax, rtol=rtol)
                    how = "exact"
                else:
                    # Bounded-memory fallback: contract `nm` *inside* the rounding sweep
                    # so the truncations after its position target the marginalised
                    # tensor. Strictly better than `hround` then marginalising (never
                    # worse, up to ~80x more accurate when `nm` sits early in the chain),
                    # though still short of the exact route when it sits mid-chain.
                    e = list(x.names).index(nm)
                    names_e = [n for n in x.names if n != nm]
                    out = SymTT(
                        hround_eliminate(
                            x.tt, y.tt, e, eps=eps, rmax=rmax, compute_device=device, rtol=rtol
                        ),
                        names_e,
                    )
                    prod = out
                    how = f"hround_eliminate (exact would need ~{gib:.1f} GiB)"
                r_prod = max(prod.tt.ranks)
                if multiplier.offload_to_cpu:
                    out = out.to(torch.device("cpu"))
                logger.info(
                    f"Eliminated {nm!r} (|dom|={x.dim_of_name(nm)}): ranks "
                    f"{r_pair[0]}x{r_pair[1]} -> {r_prod} -> {max(out.tt.ranks)} "
                    f"via {how}; scope={out.names}"
                )
                tt_factors = [t for k, t in enumerate(tt_factors) if k not in (i, j)] + [out]
            still = {n for t in tt_factors for n in t.names}
            var_order = [n for n in var_order if n in still]
            logger.info(f"After eager elimination: {len(tt_factors)} factors.")

        # Multiplication
        self.multiplier = multiplier
        if (
            contraction in ("ve", "ordered")
            and reduce_to is not None
            and len(tt_factors) > reduce_to
        ):
            # "ve": pair by how many latents the merge *closes* and sum them out on the
            # spot. "ordered": sweep the variable order, adding factors grouped by their
            # last variable. Both sum out each latent once it is closed. See `apricot.ve`.
            logger.info(
                f"{contraction} contraction of {len(tt_factors)} factors into {reduce_to} "
                f"(eliminable: {sorted(eliminate_names or [])})."
            )
            contract = ve_contract if contraction == "ve" else ordered_contract
            tt_factors, var_order = contract(
                tt_factors,
                var_order,
                eliminable=eliminate_names or [],
                reduce_to=reduce_to,
                eps=eps,
                rmax=rmax,
                max_exact_gib=max_elim_gib,
                device=device,
                offload_to_cpu=multiplier.offload_to_cpu,
            )
        elif reduce_to is not None and len(tt_factors) > reduce_to:
            msg = f"Reduce {len(tt_factors)} factors into {reduce_to} factors."
            logger.info(msg)
            tt_factors = multiplier(
                tt_factors,
                var_order,
                reduce_to=reduce_to,
                rmax=rmax,
                rmax_init=rmax_init,
                rmax_exact=rmax_exact,
                seed=seed,
                device=device,
                initial_compilation_time=initial_compilation_time + time.monotonic() - t_init_start,
            )
            logger.info(
                f"Reduce complete. {len(tt_factors)} factors remain with max ranks "
                f"{[max(f.tt.ranks) for f in tt_factors]}."
            )

        self.tt_factors = [f.to(device) for f in tt_factors]
        self.keep_names = keep_names
        self.var_order = var_order
        self.rmax = rmax
        self.eps = eps
        self.rtol = rtol

    @property
    def num_parameters(self) -> int:
        """Return the total number of parameters in the TT factors."""
        return sum(f.num_params() for f in self.tt_factors)

    def mc(self) -> float:
        """Compute the model count of the APRICOT model."""
        with torch.no_grad():
            mc = tt_inner([f.tt for f in broadcast_factors(self.tt_factors, self.var_order)]).item()
        return mc

    def fuzzy_mc(self) -> float:
        return xfuzzy_mc(self.tt_factors, self.var_order, self.multiplier.get_paired_matches)

    def model_probability(self) -> float:
        """Compute the model probability of the APRICOT model."""
        named_dims = self.tt_factors[0].named_dims
        number_of_worlds = reduce(mul, [dim for dim in named_dims.values()], 1)
        return self.mc() / number_of_worlds

    def forward(self, named_probs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            named_probs (dict[str, torch.Tensor]): Dictionary of named probabilities.
                Each key is a name, and the value is a tensor of shape (batch_size, dim_of_name).

        Returns:
            Two tensors of shape (batch_size) if `keep_names` is None, otherwise a tensor of
            shape (batch_size, dim_of_name(keep_names[0]), ..., dim_of_name(keep_names[-1])).
            The first is the mantissa of the result, the second is a log scaling term.
        """
        if not hasattr(self, "_forward_matches"):
            matches = self.multiplier.get_paired_matches(self.tt_factors, self.var_order)
            self._forward_matches = [broadcast_factors(match, self.var_order) for match in matches]
        mantissas, scales = [], []
        for match in self._forward_matches:
            m, s = tt_wmc(
                match,
                named_probs,
                name_order=self.var_order,
                keep_names=self.keep_names,
                broadcast=False,  # already broadcasted in __init__
            )
            mantissas.append(m)
            scales.append(s)
        mantissa: torch.Tensor = reduce(mul, mantissas)
        log_scale: torch.Tensor = sum(scales)
        return mantissa, log_scale

def _cap_matches(
    matches: list[list[SymTT]], max_merges: Optional[int]
) -> list[list[SymTT]]:
    """Trim a round's matches so it merges at most `max_merges` factors away.

    A match of size k removes k-1 factors from the queue. Once the budget is spent,
    the remaining matches are broken up into singletons (a group is merged partially
    if the budget only covers part of it), so the round stops exactly on target.
    """
    if max_merges is None:
        return matches
    capped: list[list[SymTT]] = []
    budget = max_merges
    for match in matches:
        if len(match) == 1 or budget <= 0:
            capped.extend([f] for f in match)
            continue
        keep = min(len(match), budget + 1)
        capped.append(match[:keep])
        capped.extend([f] for f in match[keep:])
        budget -= keep - 1
    return capped


class TreeMultiplier:
    def __init__(
        self,
        method: Literal["TTRound", "HTTRound", "HaTT", "RSI", "TCI"] = "HaTT",
        method_kwargs: dict = {},
        tree_width: int = 2,
        ntries: int = 3,
        matchmaking: Literal[
            "random", "rank_growth", "div", "shared_vars", "insertions"
        ] = "random",
        double_precision: bool = False,
        orthogonalize: bool = True,
        extract_scale: bool = False,
        start_with_standard: bool = True,
        strict_reduce_to: bool = False,
        offload_to_cpu: bool = False,
        recorder: Optional[MultiplicationRecorder] = None,
    ):
        self.method = method
        self.method_kwargs = method_kwargs
        self.tree_width = tree_width
        self.ntries = ntries
        self.matchmaking = matchmaking
        self.double_precision = double_precision
        self.orthogonalize = orthogonalize
        self.extract_scale = extract_scale
        self.start_with_standard = start_with_standard
        self.strict_reduce_to = strict_reduce_to
        self.offload_to_cpu = offload_to_cpu
        self.recorder = recorder

    def _hyperparameters_dict(self, rmax, rmax_init, rmax_exact, seed) -> dict:
        return {
            "method": self.method,
            "rmax": rmax,
            "rmax_init": rmax_init,
            "rmax_exact": rmax_exact,
            "tree_width": self.tree_width,
            "ntries": self.ntries,
            "matchmaking": self.matchmaking,
            "strict_reduce_to": self.strict_reduce_to,
            "double_precision": self.double_precision,
            "orthogonalize": self.orthogonalize,
            "extract_scale": self.extract_scale,
            "seed": seed,
        }

    def __call__(
        self,
        sym_tts: list[SymTT],
        var_order: list[str],
        reduce_to: int = 2,
        rmax: int = sys.maxsize,
        rmax_init: Optional[int] = None,
        rmax_exact: Optional[int] = None,
        seed: int = 0,
        verbose: bool = True,
        device: Optional[torch.device] = None,
        global_mc: Optional[float] = None,
        initial_compilation_time: float = 0.0,
    ) -> list[SymTT]:
        queue = sym_tts
        queue_tags: list[str] = [str(i) for i in range(len(sym_tts))]
        rmax_init = rmax_init or rmax
        rmax_exact = rmax_exact or rmax
        early = True

        if self.recorder is not None:
            self.recorder.on_start(
                sym_tts=sym_tts,
                var_order=var_order,
                hyperparameters=self._hyperparameters_dict(rmax, rmax_init, rmax_exact, seed),
                initial_compilation_time=initial_compilation_time,
                global_mc=global_mc,
                device=device,
                paired_matcher=self.get_paired_matches,
            )

        multiplications_to_do = len(queue) - reduce_to
        pbar = tqdm(total=multiplications_to_do, desc="Tree multiplications", disable=not verbose)
        while len(queue) > reduce_to:
            N_before = len(queue)
            # With strict_reduce_to, a round may not merge more factors than it takes to
            # hit `reduce_to`, so the queue lands on it exactly instead of overshooting.
            max_merges = len(queue) - reduce_to if self.strict_reduce_to else None
            if self.start_with_standard and early:
                logger.info("Early standard multiplication stage...")
                queue, queue_tags, any_in_budget, all_in_budget = self.early_exact_multiply_stage(
                    queue,
                    queue_tags,
                    var_order,
                    by=2,
                    rmax=rmax_exact,
                    device=device,
                    max_merges=max_merges,
                )
                if not any_in_budget:
                    remaining_mults = len(queue) - reduce_to
                    logger.info(
                        f"Early standard multiplication stage complete with "
                        f"{multiplications_to_do - remaining_mults} standard multiplications performed in budget."
                        f"{len(queue) - reduce_to} multiplications remain, proceeding with method {self.method}."
                    )
                    early = False
            else:
                max_group_size = math.ceil(len(queue) / reduce_to)
                if self.tree_width == -1 or max_group_size < self.tree_width:
                    by = max_group_size
                else:
                    by = self.tree_width
                # try:
                queue, queue_tags = self.multiply_stage(
                    queue,
                    queue_tags,
                    var_order,
                    by=by,
                    rmax=rmax,
                    method=self.method,
                    device=device,
                    max_merges=max_merges,
                )
                # except Exception as e:
                # logger.error(f"multiply_stage failed: {e}")
                # if self.recorder is not None:
                #     self.recorder._tracker["interrupted"] = True
                #     self.recorder._tracker["error"] = str(e)
                # pbar.close()
                # return queue
            pbar.update(N_before - len(queue))
        assert len(queue) <= reduce_to
        return queue

    def multiply_stage(
        self,
        sym_tts: list[SymTT],
        tags: list[str],
        var_order: list[str],
        by: int = 2,
        method: Optional[Literal["HTTRound", "TTRound", "HaTT", "RSI", "TCI"]] = None,
        rmax: int = sys.maxsize,
        device: Optional[torch.device] = None,
        verbose: bool = True,
        round_type: str = "method",
        max_merges: Optional[int] = None,
    ) -> tuple[list[SymTT], list[str]]:
        t_compile_start = time.monotonic()
        if by == -1:
            # multiply all at once
            matches = [sym_tts]
        else:
            matches = self.get_matches(sym_tts, var_order, by=by)
        matches = _cap_matches(matches, max_merges)
        id_to_tag = {id(s): t for s, t in zip(sym_tts, tags)}
        new_sym_tts = []
        new_tags: list[str] = []
        method = method or self.method
        match_relative_errors: list[float] = []
        # First pass: matchmaking + multiplications (timed)
        merged_results: list[tuple[SymTT, str]] = []
        for match in matches:
            if len(match) == 1:
                new_sym_tts.append(match[0])
                new_tags.append(id_to_tag[id(match[0])])
                continue
            merged_tag = "*".join(id_to_tag[id(f)] for f in match)
            fs = match
            log_scale = torch.tensor(0.0)
            if self.double_precision:
                fs = [f.double() for f in fs]
            # fs = [f.to(device) for f in fs]
            # if self.orthogonalize:
            #     fs_orth, log_scales = [], []
            #     for f in fs:
            #         f_orth, log_scale = f.orthogonalize(extract_scale=self.extract_scale)
            #         fs_orth.append(f_orth)
            #         log_scales.append(log_scale)
            #     fs = fs_orth
            #     log_scale = sum(log_scales)
            total_insertions, max_insertions, avg_insertions = count_inserted_variables(
                factor_scopes=[f.names for f in fs], var_order=var_order
            )
            logger.info(
                f"Broadcasting: {avg_insertions:.2f} variables inserted on average "
                f"(max {max_insertions}, total {total_insertions} across all factors)."
            )
            if not method.startswith("br"):
                fs = broadcast_factors(fs, var_order)

            candidates: list[SymTT] = []
            for _ in tqdm(
                range(self.ntries), disable=not verbose or self.ntries == 1, desc="Tries"
            ):
                method_kwargs = self.method_kwargs
                method_kwargs["rmax"] = rmax
                res_names = fs[0].names
                if method == "TTRound":
                    assert len(fs) == 2, "TTRound is only implemented for pairwise multiplication."
                    fs = [f.to(device) for f in fs]
                    fs = [
                        f.round(
                            eps=method_kwargs.get("eps", 1e-6),
                            rmax=rmax,
                            rtol=method_kwargs.get("rtol"),
                        )
                        if max(f.tt.ranks) > rmax
                        else f
                        for f in fs
                    ]
                    res_tt: TT = reduce(mul, (f.tt for f in fs))
                elif method == "HTTRound":
                    assert len(fs) == 2, "TTRound is only implemented for pairwise multiplication."
                    res_tt = hround(
                        fs[0].tt,
                        fs[1].tt,
                        verbose=False,
                        rmax=rmax,
                        compute_device=device,
                        # These were previously dropped, so every merge silently used
                        # `hround`'s own default eps=1e-6 regardless of the config.
                        eps=method_kwargs.get("eps", 1e-6),
                        rtol=method_kwargs.get("rtol"),
                    )
                elif method == "HaTT":
                    assert len(fs) == 2, "HaTT is only implemented for pairwise multiplication."
                    res_tt = hatt_iterative(
                        fs[0].tt,
                        fs[1].tt,
                        verbose=False,
                        compute_device=device,
                        **method_kwargs,
                    )
                elif method == "RSI":
                    res_tt = rsi([f.tt for f in fs], verbose=False, compute_device=device, **method_kwargs)
                elif method == "TCI":
                    res_tt = tci([f.tt for f in fs], verbose=False, compute_device=device, **method_kwargs)
                else:
                    raise ValueError(f"Unknown multiplication method {method}")
                if self.orthogonalize and self.extract_scale:
                    res_tt = res_tt.reinject_log_scale(log_scale)
                candidates.append(SymTT(res_tt, res_names))
            if len(candidates) == 1:
                res = candidates[0]
            else:
                ideal_score = tt_inner([f.tt for f in fs]).item() * torch.exp(log_scale).item()
                scores = [c.marginalize().item() for c in candidates]
                score_diffs = [abs(ideal_score - s) for s in scores]
                best_idx = np.argmin(score_diffs)
                res = candidates[best_idx]
                best_score_diff = score_diffs[best_idx]
                avg_score_diff = sum(score_diffs) / len(score_diffs)
                std_score_diff = math.sqrt(
                    sum((d - avg_score_diff) ** 2 for d in score_diffs) / len(score_diffs)
                )
                logger.info(f"Score diffs: {score_diffs}")
                logger.info(f"Best score diff: {best_score_diff:.3e}")
                logger.info(f"Average score diff: {avg_score_diff:.3e} (std: {std_score_diff:.3e})")
                relative_best_score_diff = best_score_diff / abs(ideal_score)
                logger.info(f"Relative error of best candidate: {relative_best_score_diff:.3e}, ")
                if relative_best_score_diff > 1e2:
                    logger.warning("Warning: best score diff is large!!!")
                match_relative_errors.append(relative_best_score_diff)
            if self.offload_to_cpu:
                res = res.to(torch.device("cpu"))
            new_sym_tts.append(res)
            new_tags.append(merged_tag)
            merged_results.append((res, merged_tag))

        round_compilation_time = time.monotonic() - t_compile_start

        if self.recorder is not None:
            self.recorder.on_round(
                round_type=round_type,
                method=method,
                new_sym_tts=new_sym_tts,
                merged_results=merged_results,
                n_factors_in=len(sym_tts),
                n_matches=len([m for m in matches if len(m) > 1]),
                relative_errors=match_relative_errors,
                round_compilation_time=round_compilation_time,
                var_order=var_order,
            )

        return new_sym_tts, new_tags

    def early_exact_multiply_stage(
        self,
        sym_tts: list[SymTT],
        tags: list[str],
        var_order: list[str],
        by: int = 2,
        rmax: int = sys.maxsize,
        device: Optional[torch.device] = None,
        max_merges: Optional[int] = None,
    ) -> tuple[list[SymTT], list[str], bool, bool]:
        """Performs an early round of exact multiplications when they fit in the rank budget.

        Returns:
            tuple[list[SymTT], list[str], bool, bool]:
              - The new list of SymTTs after multiplication.
              - The tags for each new SymTT.
              - A boolean indicating whether any multiplication could be performed in the budget.
              - A boolean indicating whether all multiplications could be performed in the budget.
        """
        t_compile_start = time.monotonic()
        matches = self.get_matches(sym_tts, var_order, by=by, matchmaking=self.matchmaking)
        matches = _cap_matches(matches, max_merges)
        id_to_tag = {id(s): t for s, t in zip(sym_tts, tags)}
        new_sym_tts = []
        new_tags: list[str] = []
        all_in_budget = True
        any_in_budget = False
        # First pass: matchmaking + exact multiplications (timed)
        merged_results: list[tuple[SymTT, str]] = []
        for match in matches:
            if len(match) == 1:
                new_sym_tts.append(match[0])
                new_tags.append(id_to_tag[id(match[0])])
                continue
            merged_tag = "*".join(id_to_tag[id(f)] for f in match)
            fs = match
            next_rmax = max(
                map(
                    lambda ranks_i: reduce(mul, ranks_i, 1),
                    zip(*(f.tt.ranks for f in broadcast_factors(fs, var_order))),
                )
            )
            if next_rmax > rmax:
                new_sym_tts.extend(fs)
                new_tags.extend(id_to_tag[id(f)] for f in fs)
                all_in_budget = False
                continue
            if self.double_precision:
                fs = [f.double() for f in fs]
            fs = [f.to(device) for f in fs]
            if self.orthogonalize and self.extract_scale:
                fs_orth, log_scales = [], []
                for f in fs:
                    f_orth, log_scale = f.orthogonalize(extract_scale=True)
                    fs_orth.append(f_orth)
                    log_scales.append(log_scale)
                fs = fs_orth
            fs = broadcast_factors(fs, var_order)
            res_tt: TT = reduce(mul, (f.tt for f in fs))
            if max(res_tt.ranks) > rmax:
                res_tt, _ = res_tt.round(rmax=rmax)
            res = SymTT(res_tt, fs[0].names)
            if self.offload_to_cpu:
                res = res.to(torch.device("cpu"))
            new_sym_tts.append(res)
            new_tags.append(merged_tag)
            merged_results.append((res, merged_tag))
            any_in_budget = True

        round_compilation_time = time.monotonic() - t_compile_start

        if self.recorder is not None and merged_results:
            self.recorder.on_round(
                round_type="exact",
                method="Exact",
                new_sym_tts=new_sym_tts,
                merged_results=merged_results,
                n_factors_in=len(sym_tts),
                n_matches=len([m for m in matches if len(m) > 1]),
                relative_errors=[0.0 for _ in merged_results],
                round_compilation_time=round_compilation_time,
                var_order=var_order,
            )

        return new_sym_tts, new_tags, any_in_budget, all_in_budget

    def get_matches(
        self,
        sym_tts: list[SymTT],
        var_order: list[str],
        by: int = 2,
        matchmaking: Optional[str] = None,
    ) -> list[list[SymTT]]:
        matchmaking = matchmaking or self.matchmaking
        if by == 2:
            return self.get_paired_matches(sym_tts, var_order, matchmaking=matchmaking)
        else:
            assert matchmaking in ["random", "shared_vars"], (
                "Only random and shared_vars "
                "matchmaking strategies are supported for non-pairwise multiplication."
            )
            num_partitions = math.ceil(len(sym_tts) / by)
            matches = partition_factors(
                sym_tts,
                method="hg_partitioning" if matchmaking == "shared_vars" else "random",
                num_partitions=num_partitions,
            )
            return matches

    def get_paired_matches(
        self, sym_tts: list[SymTT], var_order: list[str], matchmaking: Optional[str] = None
    ) -> list[list[SymTT]]:
        """Returns matches as indices. Unmatched is added a single item tuple."""
        n = len(sym_tts)
        matchmaking = matchmaking or self.matchmaking
        if matchmaking == "random":
            inds = list(range(n))
            np.random.shuffle(inds)
            matches: list[list[SymTT]] = []
            for i in range(0, n - 1, 2):
                matches.append([sym_tts[inds[i]], sym_tts[inds[i + 1]]])
            if n % 2 == 1:
                matches.append([sym_tts[inds[-1]]])
            return matches
        G = nx.Graph()
        for i in range(n):
            for j in range(i + 1, n):
                if matchmaking == "rank_growth":
                    f1, f2 = broadcast_factors([sym_tts[i], sym_tts[j]], var_order)
                    cost = -max([r1 * r2 for (r1, r2) in zip(f1.tt.ranks, f2.tt.ranks)])
                elif matchmaking == "div":
                    f1, f2 = broadcast_factors([sym_tts[i], sym_tts[j]], var_order)
                    cost = abs(f1.marginalize().item() - f2.marginalize().item())
                elif matchmaking == "shared_vars":
                    cost = len(set(sym_tts[i].names) & set(sym_tts[j].names))
                elif matchmaking == "insertions":
                    cost = -count_inserted_variables(
                        factor_scopes=[sym_tts[i].names, sym_tts[j].names], var_order=var_order
                    )
                else:
                    raise ValueError(f"Unknown matchmaking strategy {matchmaking}")
                G.add_edge(i, j, weight=cost)
        ind_matches = nx.max_weight_matching(G, maxcardinality=True)
        all_inds = set(range(n))
        matches = []
        for i, j in ind_matches:
            matches.append([sym_tts[i], sym_tts[j]])
            all_inds.discard(i)
            all_inds.discard(j)
        if n % 2 == 1:
            assert len(all_inds) == 1
            matches.append([sym_tts[all_inds.pop()]])
        assert len(all_inds) == 0
        return matches


def count_inserted_variables(
    factor_scopes: list[list[str]], var_order: list[str]
) -> tuple[int, int, float]:
    """Compute the number of variables that would need to be inserted to broadcast the factors.

    Only counts the variables that appear between the first and last variable of each factor
    in the variable order.

    Returns:
        int: total number of inserted variables across all factors
        int: maximum number of inserted variables for any factor
        float: average number of inserted variables for any factor
    """
    insertions = []
    var_order = [v for v in var_order if any(v in scope for scope in factor_scopes)]
    for scope in factor_scopes:
        if not scope:
            continue
        first, last = (
            min(scope, key=lambda v: var_order.index(v)),
            max(scope, key=lambda v: var_order.index(v)),
        )
        idx_first, idx_last = var_order.index(first), var_order.index(last)
        insertions.append(idx_last - idx_first + 1 - len(scope))
    total_insertions = sum(insertions)
    max_insertions = max(insertions)
    avg_insertions = total_insertions / len(insertions)
    return total_insertions, max_insertions, avg_insertions
