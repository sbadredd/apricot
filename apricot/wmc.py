from __future__ import annotations

from typing import Optional

import torch
from einops import rearrange
from symtt.contract import compactify_pattern
from symtt.symbolic import SymTT, broadcast_factors
from tqdm import tqdm


def tt_mc(
    tt_factors: list[SymTT],
    name_order: Optional[list[str]] = None,
    keep_names: Optional[list[str]] = None,
    show_progress: bool = True,
    broadcast: bool = True,
) -> float:
    """Mode-product approach to the multiply and marginalize algorithm for TT factors."""
    if broadcast:
        broadcasted_factors: list[SymTT] = broadcast_factors(tt_factors, name_order)
    else:
        broadcasted_factors = tt_factors
    named_dims = broadcasted_factors[0].named_dims
    device = broadcasted_factors[0].tt.cores[0].device
    mar_result = torch.eye(1, device=device)  # (1, 1)
    batch_size = 1
    if show_progress:
        iter_ = tqdm(broadcasted_factors[0].names, desc="Marginalizing")
    else:
        iter_ = broadcasted_factors[0].names
    for i, name in enumerate(iter_):
        cores = [
            f.tt.cores[i] for f in broadcasted_factors
        ]  # cores of variable i in each factor. (r_f[i], n[i], r_f[i+1]).
        M = len(cores)
        N = named_dims[name]
        # "b p1 p2 ... pM, p1 N q1, p2 N q2, ..., pM N qM -> b N q1 q2 ... qM"
        pattern_left = (
            " ".join(["b"] + [f"p{i}" for i in range(M)])
            + ", "
            + ", ".join([f"p{i} N q{i}" for i in range(M)])
        )
        pattern_right = " ".join(["b", "N"] + [f"q{i}" for i in range(M)])
        pattern = pattern_left + " -> " + pattern_right
        cpattern, _ = compactify_pattern(pattern)
        ps = [core.shape[0] for core in cores]
        X = mar_result.reshape([mar_result.shape[0]] + ps)  # (b, p1, ..., pM)
        result = torch.einsum(cpattern, X, *cores)  # (b, N, q1, ..., qM)
        result = result.reshape(batch_size, N, -1)  # (b, N, q1*...*qM)
        if keep_names and name in keep_names:
            mar_result = rearrange(result, "b n Q -> (b n) Q")
            batch_size *= N
        else:
            mar_result = result.sum(1)  # (b, q1*...*qM)
    mar_result = mar_result.squeeze(1)  # (b, 1) -> (b,)
    if keep_names is not None:
        mar_result = rearrange(
            mar_result,
            f"({' '.join(keep_names)}) -> {' '.join(keep_names)}",
            **named_dims,
        )
    return mar_result.item()


def tt_log_mc(
    tt_factors: list[SymTT],
    name_order: Optional[list[str]] = None,
    keep_names: Optional[list[str]] = None,
    show_progress: bool = True,
    broadcast: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mode-product approach to the multiply and marginalize algorithm for TT factors."""
    if broadcast:
        broadcasted_factors: list[SymTT] = broadcast_factors(tt_factors, name_order)
    else:
        broadcasted_factors = tt_factors
    named_dims = broadcasted_factors[0].named_dims
    device = broadcasted_factors[0].tt.cores[0].device
    mar_result = torch.eye(1, device=device)  # (1, 1)
    batch_size = 1
    log_scale = torch.zeros(1, device=device)
    if show_progress:
        iter_ = tqdm(broadcasted_factors[0].names, desc="Marginalizing")
    else:
        iter_ = broadcasted_factors[0].names
    for i, name in enumerate(iter_):
        cores = [
            f.tt.cores[i] for f in broadcasted_factors
        ]  # cores of variable i in each factor. (r_f[i], n[i], r_f[i+1]).
        M = len(cores)
        N = named_dims[name]
        # "b p1 p2 ... pM, p1 N q1, p2 N q2, ..., pM N qM -> b N q1 q2 ... qM"
        pattern_left = (
            " ".join(["b"] + [f"p{i}" for i in range(M)])
            + ", "
            + ", ".join([f"p{i} N q{i}" for i in range(M)])
        )
        pattern_right = " ".join(["b", "N"] + [f"q{i}" for i in range(M)])
        pattern = pattern_left + " -> " + pattern_right
        cpattern, _ = compactify_pattern(pattern)
        ps = [core.shape[0] for core in cores]
        X = mar_result.reshape([mar_result.shape[0]] + ps)  # (b, p1, ..., pM)
        result = torch.einsum(cpattern, X, *cores)  # (b, N, q1, ..., qM)
        result = result.reshape(batch_size, N, -1)  # (b, N, q1*...*qM)
        if keep_names and name in keep_names:
            mar_result = rearrange(result, "b n Q -> (b n) Q")
            batch_size *= N
            log_scale = log_scale.repeat_interleave(N)
        else:
            mar_result = result.sum(1)  # (b, q1*...*qM)
        # periodic rescaling to avoid overflow/underflow
        abs_max = mar_result.abs().amax(dim=1, keepdim=True)
        scale = torch.clamp(abs_max, min=1e-30)
        mar_result = mar_result / scale
        log_scale = log_scale + scale.log().squeeze(1)
    mar_result = mar_result.squeeze(1)  # (b, 1) -> (b,)
    if keep_names is not None:
        mar_result = rearrange(
            mar_result,
            f"({' '.join(keep_names)}) -> {' '.join(keep_names)}",
            **named_dims,
        )
    return mar_result, log_scale


def tt_wmc(
    tt_factors: list[SymTT],
    named_probs: Optional[dict[str, torch.Tensor]] = None,
    named_log_probs: Optional[dict[str, torch.Tensor]] = None,
    name_order: Optional[list[str]] = None,
    keep_names: Optional[list[str]] = None,
    show_progress: bool = False,
    broadcast: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mode-product approach to the multiply and marginalize algorithm for TT factors.

    Args:
        tt_factors: List of TT factors to multiply. Expected to be broadcasted.
        named_probs: Dictionary of named probabilities. Each key is a name, and the value is a
          tensor of shape (batch_size, dim_of_name).
        name_order: Optional list of names to order the factors by.
        keep_names: Optional list of names to keep in the result (i.e., not marginalized out).
            If some names are missing from the TT factors, the result will be broadcasted to account
            for them.
        show_progress: Whether to show a progress bar.
        broadcast: Whether to broadcast the factors before multiplying. Skip if already done.
    Returns:
        Two tensors (m, s) where m is the mantissa of the result, s is a log scaling term.
        They have shape (batch_size) if `keep_names` is None, otherwise a tensor of
        shape (batch_size, dim_of_name(keep_names[0]), ..., dim_of_name(keep_names[-1])).
        You can get
        (i) the real result as x = m * exp(s),
        (ii) the signed log result as log_abs_x = log(m.abs()) + s and sign_x = sign(m).
        (iii) the product of two results (m1, s1) and (m2, s2) as (m1 * m2, s1 + s2).
    """
    assert (named_probs is None) != (named_log_probs is None)
    use_log_probs = named_log_probs is not None
    if broadcast:
        broadcasted_factors: list[SymTT] = broadcast_factors(tt_factors, name_order)
    else:
        broadcasted_factors = tt_factors
    probs_dict = named_log_probs if use_log_probs else named_probs
    assert probs_dict is not None
    named_dims = {name: p.shape[1] for name, p in probs_dict.items()}
    named_dims_in_factors = broadcasted_factors[0].named_dims
    assert all(name in named_dims for name in named_dims_in_factors), (
        f"All names in the factors must have corresponding probabilities. "
        f"Names in factors: {named_dims_in_factors}, names in probs: {named_dims}."
    )
    device = broadcasted_factors[0].tt.cores[0].device
    mar_result = torch.eye(1, device=device)
    batch_size = probs_dict[list(probs_dict.keys())[0]].shape[0]
    # replace r0=1 with batch_size
    mar_result = mar_result.repeat(batch_size, 1)  # (b, 1)
    log_scale = torch.zeros(batch_size, device=device)
    actually_kept_names = []  # Some names might be missing from the factors
    if show_progress:
        iter_ = tqdm(broadcasted_factors[0].names, desc="Marginalizing")
    else:
        iter_ = broadcasted_factors[0].names
    for i, name in enumerate(iter_):
        # we're doing this pattern:
        # 1. mar_result <- (big tensor contraction)
        # 2. mar_result <- mar_result * probabilities
        # 3. mar_result <- sum over some dimension
        # At step 2, underflow can occur. To mitigate this, we periodically rescale and keep
        # track of the scale separately.
        cores = [
            f.tt.cores[i] for f in broadcasted_factors
        ]  # cores of variable i in each factor. Have shapes (r_f[i], n[i], r_f[i+1]).
        M = len(cores)
        N = named_dims[name]
        # "b p1 p2 ... pM, p1 N q1, p2 N q2, ..., pM N qM -> b N q1 q2 ... qM"
        pattern_left = (
            " ".join(["b"] + [f"p{i}" for i in range(M)])
            + ", "
            + ", ".join([f"p{i} N q{i}" for i in range(M)])
        )
        pattern_right = " ".join(["b", "N"] + [f"q{i}" for i in range(M)])
        pattern = pattern_left + " -> " + pattern_right
        cpattern, _ = compactify_pattern(pattern)
        ps = [core.shape[0] for core in cores]
        X = mar_result.reshape([mar_result.shape[0]] + ps)  # (b, p1, ..., pM)
        result = torch.einsum(cpattern, X, *cores)  # (b, N, q1, ..., qM)
        result = result.reshape(batch_size, N, -1)  # (b, N, q1*...*qM)
        if use_log_probs:
            # logsumexp type trick
            log_p = named_log_probs[name]
            max_log_p = log_p.amax(dim=1, keepdim=True)
            stable_probs = (log_p - max_log_p).exp()
            result = result * stable_probs[:, :, None]
            log_scale = log_scale + max_log_p.squeeze(1)
        else:
            result = result * named_probs[name][:, :, None]
        if keep_names and name in keep_names:
            mar_result = rearrange(result, "b n Q -> (b n) Q")
            batch_size *= N
            log_scale = log_scale.repeat_interleave(N)
            actually_kept_names.append(name)
        else:
            mar_result = result.sum(1)  # (b, q1*...*qM)
        # Periodic rescaling to avoid underflow
        abs_max = mar_result.abs().amax(dim=1, keepdim=True)
        scale = torch.clamp(
            abs_max, min=1e-30
        )  # Clamp is safe: when abs_max < 1e-30, mar_result values are ~0 and carry negligible gradients.
        mar_result = mar_result / scale
        log_scale = log_scale + scale.log().squeeze(1)
    mar_result = mar_result.squeeze(1)  # (b, 1) -> (b,)
    if keep_names is not None:
        # broadcast the results to the names, accounting for the ones missing from the inputs
        mar_result = rearrange(
            mar_result,
            f"(b {' '.join(actually_kept_names)}) -> b {' '.join(keep_names)}",
            **named_dims,
        )
        log_scale = rearrange(
            log_scale,
            f"(b {' '.join(actually_kept_names)}) -> b {' '.join(keep_names)}",
            **named_dims,
        )
    return mar_result, log_scale
