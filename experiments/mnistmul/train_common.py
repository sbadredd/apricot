"""Shared training loop for the MNISTMul apricot/fuzzy scripts.

Both scripts share everything except how the per-output-digit distributions
``p(Y_k | images)`` are computed: apricot marginalizes the carries jointly (exact),
fuzzy marginalizes them per factor (biased). That single difference is injected as a
``marginal_fn(named_probs) -> log_probs`` of shape ``(batch, 2N, 10)``.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from experiments.mnistmul.programs import (
    DIGIT_DOMAIN,
    a_varname,
    b_varname,
    c_varname,
    y_varname,
)
from experiments.utils.loggers import MetricsLogger

MarginalFn = Callable[[dict[str, torch.Tensor]], torch.Tensor]


PROGRAMS = ("carry", "latent")


def select_program(N: int, program: str = "carry"):
    """Return ``(factors, latent_domains, program_name)`` for the named program.

    * ``carry``  — the carries are the only latents; ``z_k`` inlined into each carry
      clause (``K = 2N``, but the middle clause is ``~10^(2N)``, so only ``N <= 2``
      can be built).
    * ``latent`` — partial-product ``P_ij`` *and* running-sum latents; every relation
      is binary, so factors stay small but ``K ~ N^2 + 2N``.

    Both prune their latent modes to reachable values (see ``domains.py``).
    """
    if program not in PROGRAMS:
        raise ValueError(f"program must be one of {PROGRAMS}, got {program!r}")
    if program == "latent":
        from experiments.mnistmul import programs_latent as mod
    else:
        from experiments.mnistmul import programs_carry as mod
    return mod.get_factors(N), mod.latent_domains(N), program


def fixed_var_order(N: int, program: str, latent_domains: dict[str, int]) -> list[str]:
    """Chain order laying the program out by output position.

    ``a0 b0 .. a_{N-1} b_{N-1}`` then, for each position ``k``, ``y_k c_k``, then the
    final ``y_{2N-1}``. Each column clause's ``{c_{k-1}, y_k, c_k}`` tail lands on
    consecutive slots, which is what makes carry elimination cheap: ``c_k`` sits directly
    between the two clauses that mention it, so summing it out never drags a variable
    across the rest of the chain.

    This matters because `apricot.mult` treats an explicit order as a directive and skips the
    front-move it applies to solver-chosen orders -- and for carries the front-move is the
    wrong move (MNISTAdd: ranks inflate 4x). The input digits are shared by every partial
    product, so unlike MNISTAdd they cannot be interleaved and stay in a leading block.

    The ``latent`` program is not supported (its ``p_ij`` latents have no positional
    chain); the caller should fall back to the solver there.
    """
    if program == "latent":
        raise ValueError("fixed_var_order does not support the latent program")
    order: list[str] = []
    for i in range(N):
        order += [a_varname(i), b_varname(i)]
    for k in range(2 * N - 1):
        order += [y_varname(k), c_varname(k)]
    order.append(y_varname(2 * N - 1))
    missing = set(latent_domains) - set(order)
    if missing:
        raise ValueError(f"fixed_var_order missed variables: {sorted(missing)}")
    return order


def build_named_probs(
    probs: torch.Tensor, N: int, latent_domains: dict[str, int]
) -> dict[str, torch.Tensor]:
    """Map the model's ``(B, 2N, 10)`` softmax to a ``named_probs`` dict.

    Inputs ``a_i``/``b_j`` get the network softmax; every other variable in
    ``latent_domains`` (outputs ``y_k``, carries, and, for the ``latent`` program, the
    partial-product/running-sum latents) gets an all-ones vector — kept as the queried
    variable if it is an output digit, marginalized otherwise.
    """
    B, device = probs.shape[0], probs.device
    named: dict[str, torch.Tensor] = {}
    for i in range(N):
        named[a_varname(i)] = probs[:, i, :]
        named[b_varname(i)] = probs[:, N + i, :]
    for name, dim in latent_domains.items():
        named[name] = torch.ones(B, dim, device=device)
    return named


def greedy_product(pred_digits: torch.Tensor, N: int) -> torch.Tensor:
    """Compose argmax input digits ``(B, 2N)`` (LSB first) into products ``(B,)``."""
    powers = torch.tensor([10**p for p in range(N)], device=pred_digits.device)
    a = (pred_digits[:, :N] * powers).sum(dim=-1)
    b = (pred_digits[:, N:] * powers).sum(dim=-1)
    return a * b


def run_epoch(
    dataloader: DataLoader,
    epoch: int,
    model: torch.nn.Module,
    marginal_fn: MarginalFn,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    loggers: list[MetricsLogger],
    phase: str,
    N: int,
    latent_domains: dict[str, int],
    eps: float,
    to_train: bool = True,
    external_loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
):
    """Run one epoch.

    ``marginal_fn`` supplies ``p(Y_k | images)`` and is used for the reported prediction
    metrics. By default the loss is the per-digit cross-entropy of those marginals; if
    ``external_loss_fn(probs, y_digits)`` is given (the SDD baseline's conditional
    log-WMC), it replaces the loss while the metrics stay identical, so every method is
    compared on the same quantities.
    """
    tloader = tqdm(dataloader, total=len(dataloader), desc=f"{phase.capitalize()} Epoch {epoch}")
    step_losses: list[torch.Tensor] = []
    cum: dict[str, list[torch.Tensor]] = defaultdict(list)
    for images, target in tloader:
        images = images.to(device)
        y_digits = target["y_digits"].to(device)  # (B, 2N)
        digit_labels = target["digit_labels"].to(device)  # (B, 2N)
        product = target["product"].to(device)  # (B,)
        if to_train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(to_train):
            probs = model(images)  # (B, 2N, 10)
            named_probs = build_named_probs(probs, N, latent_domains)
            if external_loss_fn is not None:
                loss = external_loss_fn(probs, y_digits)
                with torch.no_grad():
                    log_p = marginal_fn(named_probs)  # metrics only
            else:
                log_p = marginal_fn(named_probs)  # (B, 2N, 10) log-probs
                loss = F.nll_loss(log_p.reshape(-1, DIGIT_DOMAIN), y_digits.reshape(-1))
            step_losses.append(loss.detach().cpu().reshape(1))
            if to_train:
                loss.backward()
                # Defense-in-depth: a single non-finite grad would make
                # clip_grad_norm_ scale EVERY parameter's grad to NaN (inf * 0),
                # permanently killing the net. Zero non-finite entries first.
                for p in model.parameters():
                    if p.grad is not None:
                        torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        with torch.no_grad():
            in_pred = probs.argmax(dim=-1)  # (B, 2N)
            out_pred = log_p.argmax(dim=-1)  # (B, 2N)
            metrics = {
                "loss": loss.detach().reshape(1),
                "input_digit_acc": (in_pred == digit_labels).float().mean().reshape(1),
                "product_acc": (greedy_product(in_pred, N) == product).float(),
                "output_digit_acc": (out_pred == y_digits).float().mean().reshape(1),
                "output_number_acc": (out_pred == y_digits).all(dim=-1).float(),
            }
            step_log = {"epoch": epoch}
            for name, val in metrics.items():
                cum[name].append(val.detach().cpu())
                step_log[f"{phase}/{name}"] = val.mean().item()
            for logger in loggers:
                logger.log_metrics(step_log)
    epoch_log = {
        f"{phase}/{name}_epoch": torch.cat(vals).mean().item() for name, vals in cum.items()
    }
    epoch_log["epoch"] = epoch
    return step_losses, epoch_log
