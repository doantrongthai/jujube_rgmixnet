"""RG-MixNet — Re-parameterized Gated Mixer Network.

Ultra-lightweight convolutional architecture (83.9 K deployed parameters,
60.5 M FLOPs / 0.0302 GMACs, 0.32 MB FP32) for real-time postharvest jujube
surface defect grading on embedded edge devices.

Core Modules
------------
1. MRDW (Multi-Branch Re-parameterized Depthwise):
   - Training: parallel 3x3 DWConv + BN, 1x1 DWConv + BN, and Identity BN (stride=1).
   - Deployment: analytically fused via ``reparameterize()`` into a single
     3x3 DWConv + bias with zero inference overhead (max output diff = 0.0).
   - Always executes at stride=1 before any separate 3x3 stride-2 downsampling
     layer, preserving the Identity branch across stage-transition blocks.

2. GCM (Gated Conv Mixer):
   - Placed selectively inside the expanded space of Stage 3 (14x14) blocks:
     GroupNorm(1) -> 5x5 DWConv (spatial mixing) -> 1x1 Bottleneck MLP
     (h -> h/2 -> h, channel mixing) -> GAP Channel Gate (Sigmoid).
   - External SE blocks are omitted (``use_se=False``) to avoid double channel
     squeezing.

Architecture Layout (default 0.50x base: c1=8, c2=16, c3=24, c4=32, c5=48)
-------------------------------------------------------------------------
- Stem    (112x112,  8 ch): Conv 3x3 (s=2) -> BN -> ReLU
- Stage 1 ( 56x56,  16 ch): Expand 1x1 (8->32) -> MRDW(32) -> DW 3x3 (s=2) -> Project 1x1 (32->16)
- Stage 2 ( 28x28,  24 ch): Expand 1x1 (16->64) -> MRDW(64) -> DW 3x3 (s=2) -> Project 1x1 (64->24)
- Stage 3 ( 14x14,  32 ch):
    * Stage 3.1 (s=2): Expand 1x1 (24->96) -> MRDW(96) -> DW 3x3 (s=2) -> GCM(96) -> Project 1x1 (96->32)
    * Stage 3.2 (s=1): Expand 1x1 (32->128) -> MRDW(128) -> GCM(128) -> Project 1x1 (128->32) + DropPath + Skip
- Head    (  1x1,   48 ch): Conv 1x1 (32 -> 48) -> BN -> ReLU -> GAP -> Linear(48 -> C)

Backward Compatibility
----------------------
All PyTorch module attribute names and existing CLI variant keys (``juformer``,
``juformer_a*``, ``juformer_p_*``, ``juformer_s/l/d_s3``, ``juformer_x_*``)
are preserved identically so every archived ``.pth`` checkpoint loads with
``load_state_dict(..., strict=True)``.

Usage
-----
    python train.py --dataset jujube_ours --model rg_mixnet --seed 1 2 3 4 5
    python train.py --dataset jujube_ours --model juformer --seed 1 2 3 4 5
    python train.py --dataset jujube --model rg_mixnet_d3 --seed 1
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# Registry Metadata
# ===========================================================================

ARCH_NAME = "juformer"
ARCH_ALIASES = ["rg_mixnet", "rgmixnet", "RG-MixNet"]
DEFAULT_VARIANT = "juformer"

MODEL_CONFIGS: Dict[str, Dict] = {
    # -- Main proposed model: RG-MixNet (83.9K deploy, 60.5M FLOPs, MRDW + GCM@S3, no external SE) --
    "juformer": {
        "input_size": 224, "params_M": 0.084, "width_mult": 0.50, "use_se": False,
        "group": "base", "note": "RG-MixNet base (83.9K deploy, MRDW + GCM@S3, no external SE)",
    },
    "rg_mixnet": {
        "input_size": 224, "params_M": 0.084, "width_mult": 0.50, "use_se": False,
        "group": "base", "note": "RG-MixNet base (identical to `juformer`, 83.9K deploy)",
    },
    "juformer_a3": {
        "input_size": 224, "params_M": 0.084, "width_mult": 0.50, "use_se": False,
        "group": "alias", "note": "Alias identical to RG-MixNet base (loads archived a3 checkpoints)",
    },

    # -- Group A: Controlled 1-step component ablations --
    "juformer_a1": {
        "input_size": 224, "params_M": 0.084, "width_mult": 0.50, "use_se": False,
        "ablation": "no_repdw", "group": "component",
        "note": "1-step: -MRDW (static 3x3 DWConv)",
    },
    "juformer_a2": {
        "input_size": 224, "params_M": 0.025, "width_mult": 0.50, "use_se": False,
        "ablation": "no_token", "group": "component",
        "note": "1-step: -GCM (CNN-only, 25.2K deploy; identical to a4)",
    },
    "juformer_a4": {
        "input_size": 224, "params_M": 0.025, "width_mult": 0.50, "use_se": False,
        "ablation": "no_token", "group": "alias",
        "note": "Alias identical to `juformer_a2` (loads archived a4 checkpoints)",
    },
    "juformer_a_se": {
        "input_size": 224, "params_M": 0.085, "width_mult": 0.50, "use_se": True,
        "group": "component",
        "note": "1-step: +External SE at Stage 3 (double gating, 85.0K; identical to xs)",
    },
    "juformer_xs": {
        "input_size": 224, "params_M": 0.085, "width_mult": 0.50, "use_se": True,
        "group": "alias",
        "note": "Alias identical to `juformer_a_se` (loads archived xs checkpoints)",
    },
    "juformer_a_gate": {
        "input_size": 224, "params_M": 0.058, "width_mult": 0.50, "use_se": False,
        "ttm_gate": "none", "group": "component",
        "note": "1-step: -Channel Gate inside GCM (keep 5x5 DW + MLP, 57.9K)",
    },
    "juformer_a5": {
        "input_size": 224, "params_M": 0.026, "width_mult": 0.50, "use_se": False,
        "ablation": "baseline", "group": "component",
        "note": "Plain Inverted Residual baseline (-MRDW -GCM, 25.5K)",
    },

    # -- Group B: Controlled 1-step GCM stage-placement ablations --
    "juformer_p_s2": {
        "input_size": 224, "params_M": 0.036, "width_mult": 0.50, "use_se": False,
        "token_stages": (2,), "group": "placement",
        "note": "1-step: move GCM to Stage 2 only (28x28, 35.5K)",
    },
    "juformer_p_s3b": {
        "input_size": 224, "params_M": 0.062, "width_mult": 0.50, "use_se": False,
        "token_stages": ("3b",), "group": "placement",
        "note": "1-step: GCM in Stage 3.2 only (62.2K)",
    },
    "juformer_p_s23": {
        "input_size": 224, "params_M": 0.094, "width_mult": 0.50, "use_se": False,
        "token_stages": (2, 3), "group": "placement",
        "note": "1-step: add GCM to Stage 2 + Stage 3 (94.2K)",
    },
    "juformer_p_all": {
        "input_size": 224, "params_M": 0.097, "width_mult": 0.50, "use_se": False,
        "token_stages": (1, 2, 3), "group": "placement",
        "note": "1-step: GCM at all stages (56x56, 28x28, 14x14, 97.3K)",
    },

    # -- Group C: Width and depth scaling --
    "juformer_s": {
        "input_size": 224, "params_M": 0.168, "width_mult": 0.75, "use_se": False,
        "group": "scale", "note": "1-step: 0.75x width (167.5K deploy)",
    },
    "juformer_l": {
        "input_size": 224, "params_M": 0.272, "width_mult": 1.00, "use_se": False,
        "group": "scale", "note": "1-step: 1.00x width (272.4K deploy)",
    },
    "juformer_d_s2": {
        "input_size": 224, "params_M": 0.095, "width_mult": 0.50, "use_se": False,
        "stage2_blocks": 2, "group": "scale",
        "note": "1-step: deeper Stage 2 (2 blocks at 28x28)",
    },
    "juformer_d_s3": {
        "input_size": 224, "params_M": 0.131, "width_mult": 0.50, "use_se": False,
        "stage3_blocks": 3, "group": "scale",
        "note": "RG-MixNet-D3: deeper Stage 3 (3 blocks at 14x14, 130.7K deploy)",
    },
    "rg_mixnet_d3": {
        "input_size": 224, "params_M": 0.131, "width_mult": 0.50, "use_se": False,
        "stage3_blocks": 3, "group": "scale",
        "note": "RG-MixNet-D3 (identical to `juformer_d_s3`, 130.7K deploy)",
    },

    # -- Group D: Extended exploration variants (built on 83.9K base) --
    "juformer_x_res_ttm":  {"input_size": 224, "width_mult": 0.50, "use_se": False, "ttm_residual": True,       "group": "proposal", "note": "Base + residual skip inside GCM"},
    "juformer_x_ms_ttm":   {"input_size": 224, "width_mult": 0.50, "use_se": False, "ttm_dw_type": "rep_ms5",   "group": "proposal", "note": "Base + re-param 5x5+3x3 DWConv in GCM"},
    "juformer_x_rep_ttm":  {"input_size": 224, "width_mult": 0.50, "use_se": False, "ttm_dw_type": "rep_full5", "group": "proposal", "note": "Base + full RepDW5x5 in GCM"},
    "juformer_x_sp_gate":  {"input_size": 224, "width_mult": 0.50, "use_se": False, "ttm_gate": "spatial",      "group": "proposal", "note": "Base -> Spatial Gate in GCM (60.6K)"},
    "juformer_x_star_ttm": {"input_size": 224, "width_mult": 0.50, "use_se": False, "ttm_type": "star",         "group": "proposal", "note": "Base -> Star-operation mixer (71.0K)"},
    "juformer_x_spatial":  {"input_size": 224, "width_mult": 0.50, "use_se": True,  "attn_type": "spatial",     "group": "proposal", "note": "Base + 7x7 spatial attention at Stage 3"},
    "juformer_x_ca":       {"input_size": 224, "width_mult": 0.50, "use_se": True,  "attn_type": "ca",          "group": "proposal", "note": "Base + Coordinate Attention at Stage 3"},
    "juformer_x_silu":     {"input_size": 224, "width_mult": 0.50, "use_se": False, "act_type": "silu",         "group": "proposal", "note": "Base + SiLU activation in CNN path"},
    "juformer_x_avgmax":   {"input_size": 224, "width_mult": 0.50, "use_se": False, "pool_type": "avgmax",      "group": "proposal", "note": "Base + Dual Avg+Max pooling head"},
    "juformer_x_gem":      {"input_size": 224, "width_mult": 0.50, "use_se": False, "pool_type": "gem",         "group": "proposal", "note": "Base + Learnable GeM pooling head"},
    "juformer_x_mshead":   {"input_size": 224, "width_mult": 0.50, "use_se": False, "multi_scale_head": True,   "group": "proposal", "note": "Base + Multi-scale head (Stage 2 + Stage 3)"},
    "juformer_x_drop":     {"input_size": 224, "width_mult": 0.50, "use_se": False, "head_dropout": 0.2,        "group": "proposal", "note": "Base + Classifier dropout p=0.2"},
    "juformer_x_stem_ms":  {"input_size": 224, "width_mult": 0.50, "use_se": False, "stem_type": "deep",        "group": "proposal", "note": "Base + 2-layer enhanced stem"},
    "juformer_x_expand6":  {"input_size": 224, "width_mult": 0.50, "use_se": False, "early_expand_ratio": 6,    "group": "proposal", "note": "Base + Expand ratio 6 in Stage 1/2"},
}


def list_ablation_groups() -> Dict[str, List[str]]:
    """Return variant names grouped by experiment purpose."""
    groups: Dict[str, List[str]] = {}
    for name, cfg in MODEL_CONFIGS.items():
        groups.setdefault(cfg.get("group", "other"), []).append(name)
    return groups


# ===========================================================================
# Common Helpers
# ===========================================================================

def _round_ch(c: float, divisor: int = 8) -> int:
    return int(math.ceil(c / divisor) * divisor)


def _make_act(act_type: str = "relu") -> nn.Module:
    if act_type == "silu":
        return nn.SiLU(inplace=True)
    if act_type == "gelu":
        return nn.GELU()
    return nn.ReLU(inplace=True)


def _cbr(
    in_ch: int,
    out_ch: int,
    k: int = 1,
    s: int = 1,
    g: int = 1,
    act_type: str = "relu",
) -> nn.Sequential:
    """Standard Conv-BatchNorm-Activation block."""
    return nn.Sequential(
        nn.Conv2d(
            in_ch, out_ch, kernel_size=k, stride=s,
            padding=k // 2, groups=g, bias=False,
        ),
        nn.BatchNorm2d(out_ch),
        _make_act(act_type),
    )


class _GAPFull(nn.Module):
    """Deterministic Global Average Pool -> (B, C, 1, 1)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=[2, 3], keepdim=True)


class AvgMaxPool2d(nn.Module):
    """Dual Global Average + Global Max pooling -> (B, 2C, 1, 1)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x.mean(dim=[2, 3], keepdim=True), x.amax(dim=[2, 3], keepdim=True)], dim=1)


class GeMPool2d(nn.Module):
    """Generalized Mean Pooling (learnable exponent p)."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=1.0, max=6.0)
        return x.clamp(min=self.eps).pow(p).mean(dim=[2, 3], keepdim=True).pow(1.0 / p)


class DropPath(nn.Module):
    """Stochastic depth per sample."""

    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.bernoulli(torch.full(shape, keep, device=x.device))
        return x * mask / keep


# ===========================================================================
# Optional Attention Blocks (used only by ablations / exploration variants)
# ===========================================================================

class SEBlock(nn.Module):
    """External Squeeze-and-Excitation block (used in ablation `juformer_a_se`)."""

    def __init__(self, channels: int, reduction: int = 4, act_type: str = "relu") -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.gap = _GAPFull()
        self.fc1 = nn.Conv2d(channels, hidden, 1, bias=True)
        self.act = _make_act(act_type)
        self.fc2 = nn.Conv2d(hidden, channels, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.fc2(self.act(self.fc1(self.gap(x)))))
        return x * w


class CoordAttBlock(nn.Module):
    """Coordinate Attention (used only in exploration variant `juformer_x_ca`)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.SiLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(mid, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)
        return x * torch.sigmoid(self.conv_h(y_h)) * torch.sigmoid(self.conv_w(y_w))


class SpatialAttnBlock(nn.Module):
    """7x7 Spatial Attention (used only in exploration variant `juformer_x_spatial`)."""

    def __init__(self) -> None:
        super().__init__()
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.amax(dim=1, keepdim=True)
        return x * torch.sigmoid(self.spatial(torch.cat([avg_out, max_out], dim=1)))


class CBAMLiteBlock(nn.Module):
    """SE + 7x7 Spatial Attention."""

    def __init__(self, channels: int, reduction: int = 4, act_type: str = "relu") -> None:
        super().__init__()
        self.se = SEBlock(channels, reduction=reduction, act_type=act_type)
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.se(x)
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.amax(dim=1, keepdim=True)
        return x * torch.sigmoid(self.spatial(torch.cat([avg_out, max_out], dim=1)))


# ===========================================================================
# Module 1: MRDW — Multi-Branch Re-parameterized Depthwise
# ===========================================================================

class _KernelProxy:
    """Minimal weight container used when fusing padded 1x1 kernels with BN."""

    def __init__(self, weight: torch.Tensor, stride: int, padding: int, groups: int) -> None:
        self.weight = weight
        self.stride = stride
        self.padding = padding
        self.groups = groups


def _fuse_conv_bn_weights(
    weight: torch.Tensor, bn: nn.BatchNorm2d
) -> Tuple[torch.Tensor, torch.Tensor]:
    mean, var, gamma, beta, eps = (
        bn.running_mean, bn.running_var, bn.weight, bn.bias, bn.eps
    )
    std = (var + eps).sqrt()
    scale = (gamma / std).reshape(-1, 1, 1, 1)
    return weight * scale, beta - mean * gamma / std


class MRDW(nn.Module):
    """Module 1: Multi-Branch Re-parameterized Depthwise (MRDW).

    Training mode:
        y = Act( BN3(DW3x3(x)) + BN1(DW1x1(x)) + BN_id(x) )   [when stride=1]

    Deployment mode (after calling ``reparameterize()``):
        y = Act( FusedDW3x3(x) + bias )

    Always invoked with ``stride=1`` inside each Stage so the Identity BN
    branch is preserved across all stages including stage transitions.
    """

    def __init__(self, channels: int, stride: int = 1, act_type: str = "relu") -> None:
        super().__init__()
        self.channels = channels
        self.stride = stride

        self.dw3 = nn.Conv2d(
            channels, channels, kernel_size=3,
            stride=stride, padding=1, groups=channels, bias=False,
        )
        self.bn3 = nn.BatchNorm2d(channels)

        self.dw1 = nn.Conv2d(
            channels, channels, kernel_size=1,
            stride=stride, padding=0, groups=channels, bias=False,
        )
        self.bn1 = nn.BatchNorm2d(channels)

        self.bn_id = nn.BatchNorm2d(channels) if stride == 1 else None
        self.act = _make_act(act_type)
        self._fused: Optional[nn.Conv2d] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._fused is not None:
            return self.act(self._fused(x))
        out = self.bn3(self.dw3(x)) + self.bn1(self.dw1(x))
        if self.bn_id is not None:
            out = out + self.bn_id(x)
        return self.act(out)

    def reparameterize(self) -> None:
        """Analytically fuse all branches into a single 3x3 depthwise conv + bias."""
        if self._fused is not None:
            return

        k3, b3 = self._fuse_branch(self.dw3, self.bn3)
        k1, b1 = self._fuse_1x1(self.dw1, self.bn1)
        kid, bid = self._fuse_identity()

        fused_k = k3 + k1 + kid
        fused_b = b3 + b1 + bid

        fused = nn.Conv2d(
            self.channels, self.channels, kernel_size=3,
            stride=self.stride, padding=1, groups=self.channels, bias=True,
        ).to(device=fused_k.device, dtype=fused_k.dtype)
        fused.weight.data.copy_(fused_k)
        fused.bias.data.copy_(fused_b)

        self._fused = fused

        del self.dw3, self.bn3, self.dw1, self.bn1
        if self.bn_id is not None:
            del self.bn_id
            self.bn_id = None

    def _fuse_branch(self, conv, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
        return _fuse_conv_bn_weights(conv.weight, bn)

    def _fuse_1x1(self, conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
        k3 = F.pad(conv.weight, [1, 1, 1, 1])
        return self._fuse_branch(_KernelProxy(k3, conv.stride, conv.padding, conv.groups), bn)

    def _fuse_identity(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.bn_id is None:
            ref = self.dw3.weight if hasattr(self, "dw3") else self._fused.weight
            return (
                torch.zeros(self.channels, 1, 3, 3, device=ref.device, dtype=ref.dtype),
                torch.zeros(self.channels, device=ref.device, dtype=ref.dtype),
            )
        k = torch.zeros(
            self.channels, 1, 3, 3,
            device=self.bn_id.weight.device, dtype=self.bn_id.weight.dtype,
        )
        k[:, 0, 1, 1] = 1.0
        return _fuse_conv_bn_weights(k, self.bn_id)


class RepDWConv5x5(nn.Module):
    """Re-parameterizable 5x5 depthwise conv (used only in exploration variants)."""

    def __init__(self, channels: int, full: bool = True) -> None:
        super().__init__()
        self.channels = channels
        self.full = full

        self.dw5 = nn.Conv2d(channels, channels, 5, stride=1, padding=2, groups=channels, bias=False)
        self.bn5 = nn.BatchNorm2d(channels)
        self.dw3 = nn.Conv2d(channels, channels, 3, stride=1, padding=1, groups=channels, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        if full:
            self.dw1 = nn.Conv2d(channels, channels, 1, stride=1, padding=0, groups=channels, bias=False)
            self.bn1 = nn.BatchNorm2d(channels)
            self.bn_id = nn.BatchNorm2d(channels)
        else:
            self.dw1 = None
            self.bn1 = None
            self.bn_id = None
        self._fused: Optional[nn.Conv2d] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._fused is not None:
            return self._fused(x)
        out = self.bn5(self.dw5(x)) + self.bn3(self.dw3(x))
        if self.full:
            out = out + self.bn1(self.dw1(x)) + self.bn_id(x)
        return out

    def reparameterize(self) -> None:
        if self._fused is not None:
            return
        k5, b5 = _fuse_conv_bn_weights(self.dw5.weight, self.bn5)
        k3, b3 = _fuse_conv_bn_weights(F.pad(self.dw3.weight, [1, 1, 1, 1]), self.bn3)
        fused_k, fused_b = k5 + k3, b5 + b3
        if self.full:
            k1, b1 = _fuse_conv_bn_weights(F.pad(self.dw1.weight, [2, 2, 2, 2]), self.bn1)
            kid = torch.zeros_like(fused_k)
            kid[:, 0, 2, 2] = 1.0
            kid, bid = _fuse_conv_bn_weights(kid, self.bn_id)
            fused_k = fused_k + k1 + kid
            fused_b = fused_b + b1 + bid

        fused = nn.Conv2d(
            self.channels, self.channels, 5,
            stride=1, padding=2, groups=self.channels, bias=True,
        ).to(device=fused_k.device, dtype=fused_k.dtype)
        fused.weight.data.copy_(fused_k)
        fused.bias.data.copy_(fused_b)
        self._fused = fused

        del self.dw5, self.bn5, self.dw3, self.bn3
        if self.full:
            del self.dw1, self.bn1, self.bn_id
            self.dw1 = self.bn1 = self.bn_id = None


class _StaticDWConv(nn.Module):
    """Ablation A1/A5 replacement: static 3x3 DWConv without multi-branch fusion."""

    def __init__(self, channels: int, stride: int = 1, act_type: str = "relu") -> None:
        super().__init__()
        self.dw = _cbr(channels, channels, k=3, s=stride, g=channels, act_type=act_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dw(x)


# ===========================================================================
# Module 2: GCM — Gated Conv Mixer
# ===========================================================================

class GCM(nn.Module):
    """Module 2: Gated Conv Mixer (GCM).

    Performs decoupled spatial mixing and bottleneck channel mixing followed by
    a channel gate inside the expanded representation space of Stage 3 (14x14):

        1. GroupNorm(1, h)
        2. Spatial Mixing : 5x5 DWConv -> BN -> GELU
        3. Channel Mixing : 1x1 Conv (h -> h/2) -> BN -> GELU -> 1x1 Conv (h/2 -> h) -> BN
        4. Channel Gate   : U * Sigmoid(Conv1x1(h/2 -> h) <- GELU <- Conv1x1(h -> h/2) <- GAP(U))
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dw_type: str = "plain",      # "plain" | "rep_ms5" | "rep_full5"
        gate_type: str = "channel",  # "channel" | "spatial" | "none"
        use_residual: bool = False,
    ) -> None:
        super().__init__()
        hidden = max(channels // 2, 8)
        self.dw_type = dw_type
        self.gate_type = gate_type
        self.use_residual = use_residual

        self.norm = nn.GroupNorm(1, channels)

        if dw_type == "rep_ms5":
            self.dwconv: nn.Module = RepDWConv5x5(channels, full=False)
            self.dwbn: nn.Module = nn.Identity()
        elif dw_type == "rep_full5":
            self.dwconv = RepDWConv5x5(channels, full=True)
            self.dwbn = nn.Identity()
        else:
            self.dwconv = nn.Conv2d(
                channels, channels,
                kernel_size=kernel_size, stride=1, padding=kernel_size // 2,
                groups=channels, bias=False,
            )
            self.dwbn = nn.BatchNorm2d(channels)

        self.pw1 = nn.Conv2d(channels, hidden, 1, bias=False)
        self.pw1bn = nn.BatchNorm2d(hidden)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(hidden, channels, 1, bias=False)
        self.pw2bn = nn.BatchNorm2d(channels)

        if gate_type == "channel":
            self.gate: Optional[nn.Module] = nn.Sequential(
                _GAPFull(),
                nn.Conv2d(channels, hidden, 1, bias=True),
                nn.GELU(),
                nn.Conv2d(hidden, channels, 1, bias=True),
                nn.Sigmoid(),
            )
        elif gate_type == "spatial":
            self.gate = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
                nn.BatchNorm2d(channels),
                nn.Conv2d(channels, 1, 1, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.gate = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.act(self.dwbn(self.dwconv(x)))
        x = self.act(self.pw1bn(self.pw1(x)))
        x = self.pw2bn(self.pw2(x))
        if self.gate is not None:
            x = x * self.gate(x)
        if self.use_residual:
            x = x + residual
        return x


class StarTokenMixer(nn.Module):
    """Star-operation mixer (used only in exploration variant `juformer_x_star_ttm`)."""

    def __init__(self, channels: int, kernel_size: int = 5) -> None:
        super().__init__()
        hidden = max(channels // 2, 8)
        self.norm = nn.GroupNorm(1, channels)
        self.dwconv = nn.Conv2d(
            channels, channels, kernel_size=kernel_size,
            stride=1, padding=kernel_size // 2, groups=channels, bias=False,
        )
        self.dwbn = nn.BatchNorm2d(channels)
        self.f1 = nn.Conv2d(channels, hidden, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.f2 = nn.Conv2d(channels, hidden, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden)
        self.act = nn.GELU()
        self.proj = nn.Conv2d(hidden, channels, 1, bias=False)
        self.proj_bn = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.dwbn(self.dwconv(self.norm(x)))
        out = self.act(self.bn1(self.f1(h))) * self.bn2(self.f2(h))
        return self.proj_bn(self.proj(out)) + residual


# ===========================================================================
# Stage Builder (Standard Inverted Bottleneck scaffold for Stages 1--3)
# ===========================================================================

class StageBlock(nn.Module):
    """Standard inverted bottleneck stage unit combining MRDW and optional Stage-3 GCM.

    Forward flow:
        Expand 1x1 (x4) -> MRDW (s=1) -> [DW 3x3 s=2] -> [GCM] -> Project 1x1
        -> [DropPath + Residual Skip when stride=1 and in_ch == out_ch]
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        expand_ratio: int = 4,
        use_token: bool = True,
        use_se: bool = False,
        drop_path: float = 0.0,
        ablation_mode: Optional[str] = None,
        act_type: str = "relu",
        attn_type: str = "se",
        ttm_type: str = "tiny",
        ttm_kernel: int = 5,
        ttm_dw_type: str = "plain",
        ttm_gate: str = "channel",
        ttm_residual: bool = False,
    ) -> None:
        super().__init__()
        hidden = in_ch * expand_ratio
        self.use_res = (stride == 1 and in_ch == out_ch)

        self.expand = _cbr(in_ch, hidden, k=1, act_type=act_type)

        # Module 1: MRDW (always stride=1 to preserve Identity branch)
        use_static_dw = ablation_mode in ("no_repdw", "baseline")
        if use_static_dw:
            self.dynamic_dw: nn.Module = _StaticDWConv(hidden, stride=1, act_type=act_type)
        else:
            self.dynamic_dw = MRDW(hidden, stride=1, act_type=act_type)

        # Separate depthwise downsampling when stride == 2
        if stride == 2:
            self.downsample: nn.Module = _cbr(hidden, hidden, k=3, s=2, g=hidden, act_type=act_type)
        else:
            self.downsample = nn.Identity()

        # Module 2: GCM (enabled selectively at Stage 3)
        disable_token = ablation_mode in ("no_token", "cnn_only", "baseline")
        if not use_token or disable_token:
            self.token: nn.Module = nn.Identity()
        elif ttm_type == "star":
            self.token = StarTokenMixer(hidden, kernel_size=ttm_kernel)
        else:
            self.token = GCM(
                hidden,
                kernel_size=ttm_kernel,
                dw_type=ttm_dw_type,
                gate_type=ttm_gate,
                use_residual=ttm_residual,
            )

        self.project = nn.Sequential(
            nn.Conv2d(hidden, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

        # External attention disabled by default (`use_se=False`) to avoid double squeezing
        disable_se = ablation_mode in ("no_se", "cnn_only", "baseline")
        if not use_se or disable_se:
            self.se: nn.Module = nn.Identity()
        elif attn_type == "ca":
            self.se = CoordAttBlock(out_ch, reduction=4)
        elif attn_type == "cbam":
            self.se = CBAMLiteBlock(out_ch, reduction=4, act_type=act_type)
        elif attn_type == "spatial":
            self.se = SpatialAttnBlock()
        else:
            self.se = SEBlock(out_ch, reduction=4, act_type=act_type)

        self.drop = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.expand(x)
        x = self.dynamic_dw(x)
        x = self.downsample(x)
        x = self.token(x)
        x = self.project(x)
        x = self.se(x)
        if self.use_res:
            x = self.drop(x) + identity
        return x


# ===========================================================================
# Full Network: RGMixNet
# ===========================================================================

class RGMixNet(nn.Module):
    """RG-MixNet: Re-parameterized Gated Mixer Network."""

    def __init__(
        self,
        num_classes: int = 5,
        width_mult: float = 0.5,
        drop_path: float = 0.1,
        use_se: bool = False,
        ablation_mode: Optional[str] = None,
        token_stages: Tuple = (3,),
        stage2_blocks: int = 1,
        stage3_blocks: int = 2,
        early_expand_ratio: int = 4,
        head_channels: Optional[int] = None,
        act_type: str = "relu",
        attn_type: str = "se",
        ttm_type: str = "tiny",
        ttm_kernel: int = 5,
        ttm_dw_type: str = "plain",
        ttm_gate: str = "channel",
        ttm_residual: bool = False,
        pool_type: str = "gap",
        multi_scale_head: bool = False,
        head_dropout: float = 0.0,
        stem_type: str = "standard",
    ) -> None:
        super().__init__()
        self.multi_scale_head = multi_scale_head
        self.head_dropout_p = head_dropout

        c = lambda x: _round_ch(x * width_mult)
        c1, c2, c3, c4 = c(16), c(24), c(40), c(64)
        c5 = head_channels if head_channels is not None else c(96)

        blk_kw = dict(
            ablation_mode=ablation_mode,
            act_type=act_type,
            attn_type=attn_type,
            ttm_type=ttm_type,
            ttm_kernel=ttm_kernel,
            ttm_dw_type=ttm_dw_type,
            ttm_gate=ttm_gate,
            ttm_residual=ttm_residual,
        )

        # Stem: 224x224x3 -> 112x112x8 (at width_mult=0.50)
        if stem_type == "deep":
            self.stem: nn.Module = nn.Sequential(
                nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c1),
                _make_act(act_type),
                MRDW(c1, stride=1, act_type=act_type),
                _cbr(c1, c1, k=1, s=1, act_type=act_type),
            )
        else:
            self.stem = _cbr(3, c1, k=3, s=2, act_type=act_type)

        # Stage 1: 112x112x8 -> 56x56x16 (MRDW only)
        self.stage1 = StageBlock(
            c1, c2, stride=2,
            expand_ratio=early_expand_ratio,
            use_token=(1 in token_stages),
            use_se=False,
            **blk_kw,
        )

        # Stage 2: 56x56x16 -> 28x28x24 (MRDW only)
        s2_first = StageBlock(
            c2, c3, stride=2,
            expand_ratio=early_expand_ratio,
            use_token=(2 in token_stages),
            use_se=False,
            **blk_kw,
        )
        if stage2_blocks == 1:
            self.stage2: nn.Module = s2_first
        else:
            s2_list = [s2_first]
            for _ in range(stage2_blocks - 1):
                s2_list.append(StageBlock(
                    c3, c3, stride=1,
                    expand_ratio=early_expand_ratio,
                    use_token=(2 in token_stages),
                    use_se=False,
                    drop_path=drop_path * 0.5,
                    **blk_kw,
                ))
            self.stage2 = nn.Sequential(*s2_list)

        # Stage 3: 28x28x24 -> 14x14x32 (MRDW + GCM)
        s3a_token = (3 in token_stages)
        s3b_token = (3 in token_stages) or ("3b" in token_stages)
        s3_list = [
            StageBlock(
                c3, c4, stride=2,
                use_token=s3a_token,
                use_se=use_se,
                **blk_kw,
            )
        ]
        for idx in range(1, stage3_blocks):
            dp = drop_path * (idx / max(stage3_blocks - 1, 1))
            s3_list.append(StageBlock(
                c4, c4, stride=1,
                use_token=s3b_token,
                use_se=use_se,
                drop_path=dp,
                **blk_kw,
            ))
        self.stage3 = nn.Sequential(*s3_list)

        # Classification Head: 14x14x32 -> 14x14x48 -> GAP -> Linear(48 -> C)
        self.head = _cbr(c4, c5, k=1, act_type=act_type)

        if multi_scale_head:
            self.ms_proj = _cbr(c3, c5 // 2, k=1, act_type=act_type)
            head_dim = c5 + (c5 // 2)
        else:
            head_dim = c5

        if pool_type == "avgmax":
            self.pool: nn.Module = AvgMaxPool2d()
            cls_in_dim = head_dim * 2
        elif pool_type == "gem":
            self.pool = GeMPool2d()
            cls_in_dim = head_dim
        else:
            self.pool = nn.AdaptiveAvgPool2d(1)
            cls_in_dim = head_dim

        self.head_drop = nn.Dropout(p=head_dropout) if head_dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(cls_in_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x2 = self.stage2(x)
        x3 = self.stage3(x2)
        h = self.head(x3)
        if self.multi_scale_head:
            h2 = self.pool(self.ms_proj(x2)).flatten(1)
            h3 = self.pool(h).flatten(1)
            feat = torch.cat([h3, h2], dim=1)
        else:
            feat = self.pool(h).flatten(1)
        return self.classifier(self.head_drop(feat))

    def reparameterize(self) -> None:
        """Fuse all MRDW (and optional RepDWConv5x5) blocks for zero-overhead deployment."""
        for m in self.modules():
            if isinstance(m, (MRDW, RepDWConv5x5)):
                m.reparameterize()

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats: Dict[str, torch.Tensor] = {}
        x = self.stem(x);   feats["stem"]   = x
        x = self.stage1(x); feats["stage1"] = x
        x = self.stage2(x); feats["stage2"] = x
        x = self.stage3(x); feats["stage3"] = x
        x = self.head(x);   feats["head"]   = x
        return feats

    def __repr__(self) -> str:
        p = self.count_parameters()
        return f"RGMixNet(params={p:,}, size={p * 4 / 1024:.1f} KB)"


# ===========================================================================
# Backward-compatible class aliases
# ===========================================================================

RepDWConv = MRDW
TinyTokenMixer = GCM
EdgeJuFormerBlock = StageBlock
EdgeJuFormer = RGMixNet


# ===========================================================================
# Factory & Registry Entrypoint
# ===========================================================================

def rg_mixnet(num_classes: int = 5) -> RGMixNet:
    return RGMixNet(num_classes=num_classes, width_mult=0.5, use_se=False)


def rg_mixnet_d3(num_classes: int = 5) -> RGMixNet:
    return RGMixNet(num_classes=num_classes, width_mult=0.5, use_se=False, stage3_blocks=3)


def edgejuformer(num_classes: int = 5) -> RGMixNet:
    return rg_mixnet(num_classes=num_classes)


def edgejuformer_s(num_classes: int = 5) -> RGMixNet:
    return RGMixNet(num_classes=num_classes, width_mult=0.75, use_se=False)


def edgejuformer_l(num_classes: int = 5) -> RGMixNet:
    return RGMixNet(num_classes=num_classes, width_mult=1.0, use_se=False)


def edgejuformer_xs(num_classes: int = 5) -> RGMixNet:
    return RGMixNet(num_classes=num_classes, width_mult=0.5, use_se=True)


def build_model(
    name: str = "rg_mixnet",
    num_classes: int = 5,
    in_channels: int = 3,
    pretrained: bool = False,
    **kwargs,
) -> RGMixNet:
    """Build RG-MixNet (or any registered ablation/scaling variant)."""
    cfg = MODEL_CONFIGS.get(name)
    if cfg is None:
        raise ValueError(
            f"Unknown variant '{name}'. Choose from: {list(MODEL_CONFIGS)}"
        )

    model = RGMixNet(
        num_classes=num_classes,
        width_mult=cfg.get("width_mult", 0.5),
        use_se=cfg.get("use_se", False),
        ablation_mode=cfg.get("ablation"),
        token_stages=cfg.get("token_stages", (3,)),
        stage2_blocks=cfg.get("stage2_blocks", 1),
        stage3_blocks=cfg.get("stage3_blocks", 2),
        early_expand_ratio=cfg.get("early_expand_ratio", 4),
        head_channels=cfg.get("head_channels"),
        act_type=cfg.get("act_type", "relu"),
        attn_type=cfg.get("attn_type", "se"),
        ttm_type=cfg.get("ttm_type", "tiny"),
        ttm_kernel=cfg.get("ttm_kernel", 5),
        ttm_dw_type=cfg.get("ttm_dw_type", "plain"),
        ttm_gate=cfg.get("ttm_gate", "channel"),
        ttm_residual=cfg.get("ttm_residual", False),
        pool_type=cfg.get("pool_type", "gap"),
        multi_scale_head=cfg.get("multi_scale_head", False),
        head_dropout=cfg.get("head_dropout", 0.0),
        stem_type=cfg.get("stem_type", "standard"),
    )

    if in_channels != 3:
        old = model.stem[0]
        model.stem[0] = nn.Conv2d(
            in_channels,
            old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            bias=False,
        )

    model.num_classes = num_classes
    return model


if __name__ == "__main__":
    x = torch.randn(2, 3, 224, 224)
    print(f"{'Variant':<22} {'Group':<10} {'Train':>9} {'Deploy':>9} {'Diff':>10}  Note")
    print("-" * 104)
    for name, cfg in MODEL_CONFIGS.items():
        m = build_model(name, num_classes=5)
        m.eval()
        p_tr = m.count_parameters()
        with torch.no_grad():
            y1 = m(x)
        m.reparameterize()
        p_dp = m.count_parameters()
        with torch.no_grad():
            y2 = m(x)
        diff = (y1 - y2).abs().max().item()
        print(f"{name:<22} {cfg['group']:<10} {p_tr:>9,} {p_dp:>9,} {diff:>10.2e}  {cfg['note']}")
