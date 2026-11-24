"""Weight quantization of one SmolVLA component at a time (simulated).

Weights of ``nn.Linear`` / ``nn.Conv2d`` layers are rounded in place to a ``bits``-bit symmetric
grid with one scale per output channel, then stored back in their original dtype. The model
still runs in floating point, so this measures how much accuracy a component loses to weight
precision, not the speed-up. It is the sensitivity probe: which part of a VLA tolerates low
precision, judged by closed-loop success rather than by reconstruction error.

The scale of each channel is chosen by a small search over clipping ranges that minimises the
channel's squared error. Scaling to the largest weight wastes most levels on a few outliers at
4 bits and would overstate the damage.
"""

import torch
from torch import nn

COMPONENTS = ("vision", "lm", "expert", "other")
_CLIP_RATIOS = tuple(1.0 - 0.05 * i for i in range(15))  # 1.00, 0.95, ..., 0.30 of max |w|


def component_of(name: str) -> str:
    """SmolVLA component a parameter or module name belongs to."""
    if "vision_model" in name:
        return "vision"
    if "lm_expert" in name:
        return "expert"
    if "text_model" in name:
        return "lm"
    return "other"


def parse_spec(spec: str) -> tuple[str, int]:
    """'expert:4' -> ('expert', 4). Component is one of COMPONENTS or 'all'."""
    component, _, bits = spec.partition(":")
    if component not in (*COMPONENTS, "all") or not bits.isdigit() or not 2 <= int(bits) <= 16:
        raise ValueError(
            f"quantization spec must be <vision|lm|expert|other|all>:<bits>, got {spec!r}"
        )
    return component, int(bits)


def quantize_rows(rows: torch.Tensor, bits: int) -> torch.Tensor:
    """Round each row of a float matrix to a symmetric ``bits``-bit grid (MSE-optimal clipping)."""
    qmax = 2 ** (bits - 1) - 1
    max_abs = rows.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
    best = torch.empty_like(rows)
    best_err = torch.full((rows.shape[0], 1), float("inf"), device=rows.device)
    for ratio in _CLIP_RATIOS:
        scale = max_abs * ratio / qmax
        candidate = (rows / scale).round().clamp_(-qmax, qmax) * scale
        err = (candidate - rows).pow(2).sum(dim=1, keepdim=True)
        better = err < best_err
        best = torch.where(better, candidate, best)
        best_err = torch.where(better, err, best_err)
    return best


@torch.no_grad()
def fake_quantize_weights(policy: nn.Module, component: str, bits: int) -> dict:
    """Quantize the weights of one component in place. Returns what was changed."""
    n_layers = n_params = 0
    err_sq = norm_sq = 0.0
    for name, module in policy.named_modules():
        if not isinstance(module, nn.Linear | nn.Conv2d):
            continue
        if component != "all" and component_of(name) != component:
            continue
        weight = module.weight
        w = weight.detach().float()
        rows = w.reshape(w.shape[0], -1)
        quantized = quantize_rows(rows, bits)
        err_sq += float((quantized - rows).pow(2).sum())
        norm_sq += float(rows.pow(2).sum())
        weight.copy_(quantized.reshape_as(w).to(weight.dtype))
        n_layers += 1
        n_params += weight.numel()
    if n_layers == 0:
        raise ValueError(f"no Linear/Conv2d layers found for component {component!r}")
    return {
        "component": component,
        "bits": bits,
        "layers": n_layers,
        "params_m": n_params / 1e6,
        "relative_weight_error": (err_sq / norm_sq) ** 0.5,
    }
