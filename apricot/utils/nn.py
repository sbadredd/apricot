from __future__ import annotations

import logging

import scipy
import torch

# Debug mode will do extra input checks and print debug information.
# Use with `DEBUG=1 python ...` or `export DEBUG=1`.
# DEBUG = os.getenv("DEBUG", "0") == "1"
DEBUG = True


logger = logging.getLogger(__name__)


def get_sigmoid_coeffs(val_at_0: float, val_at_1: float) -> tuple[float, float]:
    """Get coefficients a,b such that sigmoid(a * x + b) has the desired values at 0 and 1.

    Args:
        val_at_0: Desired value of sigmoid at x=0.
        val_at_1: Desired value of sigmoid at x=1.

    Returns:
        a, b: Coefficients such that sigmoid(a * x + b) has the desired values.
    """
    logit_0 = scipy.special.logit(val_at_0)
    logit_1 = scipy.special.logit(val_at_1)

    a = logit_1 - logit_0
    b = logit_0

    return a, b


class ClippedLogWithGrad(torch.autograd.Function):
    """Clipped log(x) in [log(eps),log(1)] with living gradients at the boundaries."""

    @staticmethod
    def forward(ctx, m: torch.Tensor, s: torch.Tensor, eps: float) -> torch.Tensor:
        """
        m, s: tensors (broadcastable)
        eps: scalar float or 0-d tensor
        """
        # compute log(x) without forming x
        logx = torch.log(m) + s

        log_eps = torch.log(torch.as_tensor(eps, device=logx.device, dtype=logx.dtype))
        log_one = torch.zeros((), device=logx.device, dtype=logx.dtype)

        # region masks
        region1 = (m <= 0) | (logx < log_eps)
        region2 = (logx >= log_eps) & (logx <= log_one)
        region3 = logx > log_one

        # forward output
        out = torch.where(region1, log_eps, torch.where(region2, logx, log_one))

        # save for backward
        ctx.save_for_backward(m, s, region1, region2, region3)
        ctx.eps = eps

        return out

    @staticmethod
    def backward(ctx, grad_out):
        m, s, region1, region2, region3 = ctx.saved_tensors
        eps = ctx.eps

        # The function is a *value*-clamp of log(x) with x = m * exp(s), i.e.
        # f = clip(log(m) + s). Its gradient w.r.t. (m, s) is (1/m, 1) — completely
        # independent of exp(s). The previous implementation instead formed
        # ``exp_s = exp(s)`` and ``x = m * exp_s`` explicitly and multiplied by them;
        # when the WMC log-scale ``s`` is large those overflow to +/-inf (and even a
        # single inf gradient makes ``clip_grad_norm_`` turn EVERY parameter's grad
        # into NaN via ``inf * 0``, permanently killing training). We keep the forward
        # value-clamping but flow a bounded log-gradient in every region ("living
        # gradient" so the boundary can still be escaped): ``m`` is floored to +/-eps to
        # stay finite and sign-correct, and never form exp(s) at all.
        del region1, region2, region3  # no longer branch on the value regions
        m_safe = torch.where(m >= 0, m.clamp(min=eps), m.clamp(max=-eps))
        grad_m = grad_out / m_safe
        grad_s = grad_out * torch.ones_like(s)
        return grad_m, grad_s, None


def clipped_log(m: torch.Tensor, s: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Clipped log(x) in [log(eps),log(1)] with living gradients at the boundaries.

    Args:
        m: tensor of mantissas such that x = m * exp(s)
        s: tensor of log scales such that x = m * exp(s)
        eps: scalar float or 0-d tensor
    """
    return ClippedLogWithGrad.apply(m, s, eps)


class ClippedLogOneMinusWithGrad(torch.autograd.Function):
    """Clipped log(1 - x) in [log(eps), log(1-eps)] with living gradients at the boundaries."""

    @staticmethod
    def forward(ctx, m, s, eps):
        """
        m, s: tensors (broadcastable)
        eps: scalar float or 0-d tensor
        """
        logx = torch.log(m) + s

        log_eps = torch.log(torch.as_tensor(eps, device=logx.device, dtype=logx.dtype))
        log_one_minus_eps = torch.log(
            torch.as_tensor(1.0 - eps, device=logx.device, dtype=logx.dtype)
        )

        # region masks
        region1 = (m <= 0) | (logx < log_eps)
        region2 = (logx >= log_eps) & (logx <= log_one_minus_eps)
        region3 = logx > log_one_minus_eps

        # forward outputs
        out = torch.where(
            region1,
            torch.log(torch.as_tensor(1.0 - eps, device=logx.device, dtype=logx.dtype)),
            torch.where(
                region2,
                torch.log1p(-m * torch.exp(s)),
                torch.log(torch.as_tensor(eps, device=logx.device, dtype=logx.dtype)),
            ),
        )

        ctx.save_for_backward(m, s, region1, region2, region3)
        ctx.eps = eps

        return out

    @staticmethod
    def backward(ctx, grad_out):
        m, s, region1, region2, region3 = ctx.saved_tensors
        eps = ctx.eps

        exp_s = torch.exp(s)
        x = m * exp_s

        grad_m = torch.zeros_like(m)
        grad_s = torch.zeros_like(s)

        # ---- Region 2: normal behavior ----
        # d/dx log(1-x) = -1 / (1-x)
        dfdx = -1.0 / (1.0 - x)
        dxdm = exp_s
        dxds = x
        grad_m = torch.where(region2, grad_out * dfdx * dxdm, grad_m)
        grad_s = torch.where(region2, grad_out * dfdx * dxds, grad_s)

        # ---- Region 1: clipped at x = eps ----
        # d/dx log(1-x)|_{x=eps} = -1 / (1-eps)
        dfdx = -1.0 / (1.0 - eps)
        grad_m = torch.where(region1, grad_out * dfdx * dxdm, grad_m)
        grad_s = torch.where(region1, grad_out * dfdx * dxds, grad_s)

        # ---- Region 3: clipped at x = 1-eps ----
        # d/dx log(1-x)|_{x=1-eps} = -1 / eps
        dfdx = -1.0 / eps
        grad_m = torch.where(region3, grad_out * dfdx * dxdm, grad_m)
        grad_s = torch.where(region3, grad_out * dfdx * dxds, grad_s)

        return grad_m, grad_s, None


def clipped_log1m(m: torch.Tensor, s: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Clipped log(1 - x) in [log(eps), log(1-eps)] with living gradients at the boundaries.

    Args:
        m: tensor of mantissas such that x = m * exp(s)
        s: tensor of log scales such that x = m * exp(s)
        eps: scalar float or 0-d tensor
    """
    return ClippedLogOneMinusWithGrad.apply(m, s, eps)
