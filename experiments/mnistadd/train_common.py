"""Shared training loop for the MNISTAdd apricot/fuzzy/sdd scripts.

The three scripts differ only in how ``p(Y_k | images)`` is obtained (and, for apricot/sdd,
in the log-WMC loss). That difference is injected as a ``marginal_fn(named_probs) ->
log_probs`` of shape ``(batch, N+1, 10)`` plus an optional ``external_loss_fn``.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from experiments.mnistadd.programs import DIGIT_DOMAIN, a_varname, b_varname
from experiments.utils.loggers import MetricsLogger

MarginalFn = Callable[[dict[str, torch.Tensor]], torch.Tensor]


def build_named_probs(
    probs: torch.Tensor, N: int, latent_domains: dict[str, int]
) -> dict[str, torch.Tensor]:
    """Map the model's ``(B, 2N, 10)`` softmax to a ``named_probs`` dict.

    Inputs ``a_i``/``b_i`` get the network softmax; every other variable in
    ``latent_domains`` (the output digits ``y_k`` and the carries ``c_i``) gets an
    all-ones vector — kept as the queried variable if it is the output digit under
    query, marginalized otherwise.
    """
    B, device = probs.shape[0], probs.device
    named: dict[str, torch.Tensor] = {}
    for i in range(N):
        named[a_varname(i)] = probs[:, i, :]
        named[b_varname(i)] = probs[:, N + i, :]
    for name, dim in latent_domains.items():
        named[name] = torch.ones(B, dim, device=device)
    return named


def make_optimizer(model: torch.nn.Module, cfg) -> tuple[torch.optim.Optimizer, object | None]:
    """Adam plus an optional per-epoch LR schedule, shared by all three scripts.

    ``lr_schedule``: ``none`` (default), ``cosine`` (anneal ``lr`` -> ``lr_min`` over
    ``epochs``) or ``step`` (multiply by ``lr_gamma`` every ``lr_step_size`` epochs).

    Worth having because on this task the *only* lever on the headline metric is per-digit
    perception: the reasoning layer is exact, so ``output_number_acc ~
    input_digit_acc**(2N)`` and at ``N=15`` a 0.990 -> 0.995 per-digit gain moves the
    number accuracy 0.74 -> 0.86. Annealing the LR is the standard way to buy that last
    fraction of a percent.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.lr))
    kind = str(cfg.get("lr_schedule", "none") or "none").lower()
    if kind in ("none", "null"):
        return optimizer, None
    if kind == "cosine":
        return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(cfg.epochs), eta_min=float(cfg.get("lr_min", 0.0))
        )
    if kind == "step":
        return optimizer, torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(cfg.get("lr_step_size", 10)),
            gamma=float(cfg.get("lr_gamma", 0.3)),
        )
    raise ValueError(f"lr_schedule must be none|cosine|step, got {kind!r}")


def greedy_sum_digits(pred_digits: torch.Tensor, N: int) -> torch.Tensor:
    """Column-add the argmax input digits ``(B, 2N)`` into the sum's digits ``(B, N+1)``.

    Done digit-wise rather than by composing the two numbers and adding: at ``N=100`` the
    operands are ~10^100 and no integer dtype can hold them. Comparing the result to
    ``y_digits`` is exactly the "does the greedy reading of the images give the right sum"
    check, at any ``N``.
    """
    a, b = pred_digits[:, :N], pred_digits[:, N:]
    carry = torch.zeros_like(a[:, 0])
    digits = []
    for k in range(N):
        total = a[:, k] + b[:, k] + carry
        digits.append(total % 10)
        carry = total // 10
    digits.append(carry)
    return torch.stack(digits, dim=1)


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

    ``marginal_fn`` supplies ``p(Y_k | images)`` and drives the reported prediction
    metrics. By default the loss is the per-digit cross-entropy of those marginals; if
    ``external_loss_fn(probs, y_digits)`` is given (apricot's / SDD's conditional log-WMC) it
    replaces the loss while the metrics stay identical, so every method is compared on the
    same quantities.
    """
    tloader = tqdm(dataloader, total=len(dataloader), desc=f"{phase.capitalize()} Epoch {epoch}")
    step_losses: list[torch.Tensor] = []
    cum: dict[str, list[torch.Tensor]] = defaultdict(list)
    for images, target in tloader:
        images = images.to(device)
        y_digits = target["y_digits"].to(device)  # (B, N+1)
        digit_labels = target["digit_labels"].to(device)  # (B, 2N)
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
                log_p = marginal_fn(named_probs)  # (B, N+1, 10) log-probs
                loss = F.nll_loss(log_p.reshape(-1, DIGIT_DOMAIN), y_digits.reshape(-1))
            step_losses.append(loss.detach().cpu().reshape(1))
            if to_train:
                loss.backward()
                # Defense-in-depth: a single non-finite grad would make clip_grad_norm_
                # scale EVERY parameter's grad to NaN (inf * 0). Zero them first.
                for p in model.parameters():
                    if p.grad is not None:
                        torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        with torch.no_grad():
            in_pred = probs.argmax(dim=-1)  # (B, 2N)
            out_pred = log_p.argmax(dim=-1)  # (B, N+1)
            metrics = {
                "loss": loss.detach().reshape(1),
                "input_digit_acc": (in_pred == digit_labels).float().mean().reshape(1),
                "sum_acc": (greedy_sum_digits(in_pred, N) == y_digits).all(dim=-1).float(),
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
