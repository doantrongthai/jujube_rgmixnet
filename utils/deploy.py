"""Unified deployment / structural re-parameterization utilities.

Ensures fair A*/Q1 efficiency comparison by fusing multi-branch training blocks
(e.g., JuFormer RepDWConv, timm MobileOne, RepVGG, FastViT, RepGhostNet) into
their deployment-time single-branch graphs before measuring deploy parameters,
FLOPs/GMACs, model size, and inference latency.
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def get_model_size_mb(model: nn.Module) -> float:
    """In-memory weight + buffer footprint in MB (float32 baseline)."""
    params = sum(p.numel() for p in model.parameters())
    buffers = sum(b.numel() for b in model.buffers())
    return (params + buffers) * 4 / (1024 ** 2)


def get_flops_gmacs(
    model: nn.Module,
    input_size: int,
    in_channels: int = 3,
) -> Optional[float]:
    """Compute GMACs (= GFLOPs / 2) via ptflops or thop on a cloned CPU/eval model.

    Always operates on a clean copy so profiling hooks never pollute the caller's
    model or checkpoint state_dict.
    """
    probe = copy.deepcopy(model).eval()
    device = next(probe.parameters()).device

    # --- ptflops (preferred: clean, accurate, does not mutate state_dict buffers) ---
    try:
        import ptflops
        macs_str, _ = ptflops.get_model_complexity_info(
            probe,
            input_res=(in_channels, input_size, input_size),
            as_strings=True,
            verbose=False,
            print_per_layer_stat=False,
        )
        parts = macs_str.split()
        value = float(parts[0])
        unit = parts[1] if len(parts) > 1 else ""
        if "G" in unit:
            return round(value, 4)
        if "M" in unit:
            return round(value / 1_000.0, 4)
        if "K" in unit:
            return round(value / 1_000_000.0, 4)
        return round(value / 1e9, 4)
    except Exception:
        pass

    # --- thop fallback ---
    try:
        from thop import profile as thop_profile
        dummy = torch.zeros(1, in_channels, input_size, input_size, device=device)
        macs, _ = thop_profile(probe, inputs=(dummy,), verbose=False)
        return round(float(macs) / 1e9, 4)
    except Exception:
        pass

    return None


def _has_timm_reparam(model: nn.Module) -> bool:
    for m in model.modules():
        if hasattr(m, "reparameterize") or hasattr(m, "fuse_reparam") or hasattr(m, "switch_to_deploy"):
            return True
    return False


def reparameterize_for_deploy(
    model: nn.Module,
    input_size: int = 224,
    in_channels: int = 3,
    verify: bool = True,
) -> Tuple[nn.Module, Dict]:
    """Return a deployment-ready (fused) deep copy of *model* plus verification info.

    The original *model* is never mutated, so saved training checkpoints remain
    100% compatible with standard ``load_state_dict()``.
    """
    src = model.eval()
    device = next(src.parameters()).device
    params_train = count_parameters(src)

    deploy_model = copy.deepcopy(src).eval().to(device)
    method = "none"

    x_check: Optional[torch.Tensor] = None
    y_before: Optional[torch.Tensor] = None
    if verify:
        gen = torch.Generator(device="cpu").manual_seed(0)
        x_check = torch.randn(2, in_channels, input_size, input_size, generator=gen).to(device)
        with torch.no_grad():
            y_before = src(x_check)

    # 1. Custom model reparameterize() (e.g., JuFormer RepDWConv)
    if callable(getattr(deploy_model, "reparameterize", None)):
        deploy_model.reparameterize()
        deploy_model.eval().to(device)
        method = "model.reparameterize"
    # 2. timm re-parameterizable models (MobileOne, RepVGG, FastViT, RepGhostNet, ...)
    elif _has_timm_reparam(deploy_model):
        try:
            from timm.utils import reparameterize_model
            deploy_model = reparameterize_model(deploy_model).eval().to(device)
            method = "timm.reparameterize_model"
        except Exception:
            for m in deploy_model.modules():
                if callable(getattr(m, "reparameterize", None)):
                    m.reparameterize()
                elif callable(getattr(m, "switch_to_deploy", None)):
                    m.switch_to_deploy()
            deploy_model.eval().to(device)
            method = "module.reparameterize"

    params_deploy = count_parameters(deploy_model)
    verify_max_diff: Optional[float] = None
    if verify and x_check is not None and y_before is not None:
        with torch.no_grad():
            y_after = deploy_model(x_check)
        verify_max_diff = float((y_before - y_after).abs().max().item())

    info = {
        "reparam_method": method,
        "params_train": params_train,
        "params_train_M": round(params_train / 1e6, 4),
        "params_deploy": params_deploy,
        "params_deploy_M": round(params_deploy / 1e6, 4),
        "model_size_deploy_mb": round(get_model_size_mb(deploy_model), 3),
        "reparam_verify_max_diff": round(verify_max_diff, 8) if verify_max_diff is not None else None,
    }
    return deploy_model, info
