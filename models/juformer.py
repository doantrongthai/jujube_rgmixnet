"""
JuFormer — Ultra-Lightweight Re-parameterized Convolutional Token-Mixing Network
--------------------------------------------------------------------------------

Main proposed baseline (`juformer`, width_mult=0.50, 83.9K deploy params, 0.0369 GMACs):
    - Formerly `juformer_a3` (removed redundant Stage-3 SEBlock because TinyTokenMixer
      already performs GAP-based channel gating — eliminating double squeezing).
    - Channels: c1=8, c2=16, c3=24, c4=32, c5=48.

Built-in Ablation & Proposal Suite (each = 1 exact transformation from 83.9K `juformer`):
    Group A — Component Ablations (`juformer_a1`, `juformer_a2`, `juformer_a_se`, `juformer_a_gate`, `juformer_a5`)
    Group B — Stage Placement Ablations (`juformer_p_s2`, `juformer_p_s3b`, `juformer_p_s23`, `juformer_p_all`)
    Group C — Width & Depth Scaling (`juformer_s`, `juformer_l`, `juformer_d_s2`, `juformer_d_s3`)
    Group D — 14 Architectural Proposals built on the 83.9K no-SE base (`juformer_x_*`)

Usage:
    python train.py --dataset jujube_ours --model juformer --seed 1 2 3 4 5
    python train.py --dataset jujube_ours --model juformer_x_res_ttm --seed 1
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Registry metadata
# ============================================================

ARCH_NAME = "juformer"

MODEL_CONFIGS: Dict[str, Dict] = {
    # ── Main proposed baseline (83.9K deploy, 0.0369 GMACs, no redundant SE) ─
    "juformer":    {"input_size": 224, "width_mult": 0.50, "use_se": False, "group": "base",  "note": "Main proposed baseline (83.9K, RepDW + TTM@S3, no SE)"},
    "juformer_a3": {"input_size": 224, "width_mult": 0.50, "use_se": False, "group": "alias", "note": "Alias identical to main `juformer` (loads kept a3 ckpts)"},

    # ── Group A: Component ablations (exact 1-step transformations from 83.9K `juformer`) ─
    "juformer_a1":     {"input_size": 224, "width_mult": 0.50, "use_se": False, "ablation": "no_repdw", "group": "component", "note": "1-step: -RepDWConv (static 3x3 DWConv)"},
    "juformer_a2":     {"input_size": 224, "width_mult": 0.50, "use_se": False, "ablation": "no_token", "group": "component", "note": "1-step: -TinyTokenMixer (25.2K; identical to kept a4)"},
    "juformer_a4":     {"input_size": 224, "width_mult": 0.50, "use_se": False, "ablation": "no_token", "group": "alias",     "note": "Alias identical to `juformer_a2` (loads kept a4 ckpts)"},
    "juformer_a_se":   {"input_size": 224, "width_mult": 0.50, "use_se": True,                            "group": "component", "note": "1-step: +SEBlock at Stage 3 (85.0K; identical to kept xs)"},
    "juformer_xs":     {"input_size": 224, "width_mult": 0.50, "use_se": True,                            "group": "alias",     "note": "Alias identical to `juformer_a_se` (loads kept xs ckpts)"},
    "juformer_a_gate": {"input_size": 224, "width_mult": 0.50, "use_se": False, "ttm_gate": "none",       "group": "component", "note": "1-step: -TTM channel gate (keep TTM DW+MLP, 57.9K)"},
    "juformer_a5":     {"input_size": 224, "width_mult": 0.50, "use_se": False, "ablation": "baseline", "group": "component", "note": "Plain Inverted Residual baseline (-RepDW -TTM, 25.5K)"},

    # ── Group B: Stage placement ablations (1-step from 83.9K no-SE base) ─
    "juformer_p_s2":  {"input_size": 224, "width_mult": 0.50, "use_se": False, "token_stages": (2,),      "group": "placement", "note": "1-step: move TTM to Stage 2 only (28x28, 36.6K)"},
    "juformer_p_s3b": {"input_size": 224, "width_mult": 0.50, "use_se": False, "token_stages": ("3b",),   "group": "placement", "note": "1-step: TTM only at last block of Stage 3 (62.8K)"},
    "juformer_p_s23": {"input_size": 224, "width_mult": 0.50, "use_se": False, "token_stages": (2, 3),    "group": "placement", "note": "1-step: add TTM to Stage 2 + Stage 3 (94.2K)"},
    "juformer_p_all": {"input_size": 224, "width_mult": 0.50, "use_se": False, "token_stages": (1, 2, 3), "group": "placement", "note": "1-step: TTM at all stages (56x56, 28x28, 14x14, 97.3K)"},

    # ── Group C: Width & depth scaling (1-step from 83.9K no-SE base) ─────
    "juformer_s":    {"input_size": 224, "width_mult": 0.75, "use_se": False,                   "group": "scale", "note": "1-step: 1.5x width (no SE, 168.1K deploy)"},
    "juformer_l":    {"input_size": 224, "width_mult": 1.00, "use_se": False,                   "group": "scale", "note": "1-step: 2.0x width (no SE, 272.4K deploy)"},
    "juformer_d_s2": {"input_size": 224, "width_mult": 0.50, "use_se": False, "stage2_blocks": 2, "group": "scale", "note": "1-step: deeper Stage 2 (2 blocks at 28x28)"},
    "juformer_d_s3": {"input_size": 224, "width_mult": 0.50, "use_se": False, "stage3_blocks": 3, "group": "scale", "note": "1-step: deeper Stage 3 (3 blocks at 14x14)"},

    # ── Group D: 14 Architectural proposals built on NEW 83.9K no-SE base ─
    "juformer_x_res_ttm":  {"input_size": 224, "width_mult": 0.50, "use_se": False, "ttm_residual": True,       "group": "proposal", "note": "83.9K + residual skip inside TinyTokenMixer"},
    "juformer_x_ms_ttm":   {"input_size": 224, "width_mult": 0.50, "use_se": False, "ttm_dw_type": "rep_ms5",   "group": "proposal", "note": "83.9K + re-param 5x5+3x3 DWConv in TTM (0 deploy overhead)"},
    "juformer_x_rep_ttm":  {"input_size": 224, "width_mult": 0.50, "use_se": False, "ttm_dw_type": "rep_full5", "group": "proposal", "note": "83.9K + full RepDW5x5 in TTM (0 deploy overhead)"},
    "juformer_x_sp_gate":  {"input_size": 224, "width_mult": 0.50, "use_se": False, "ttm_gate": "spatial",      "group": "proposal", "note": "83.9K -> Spatial Gate in TTM (60.6K deploy)"},
    "juformer_x_star_ttm": {"input_size": 224, "width_mult": 0.50, "use_se": False, "ttm_type": "star",         "group": "proposal", "note": "83.9K -> Star-operation token mixer (71.0K deploy)"},
    "juformer_x_spatial":  {"input_size": 224, "width_mult": 0.50, "use_se": True,  "attn_type": "spatial",     "group": "proposal", "note": "83.9K + 7x7 spatial attention only at Stage 3 (no SE)"},
    "juformer_x_ca":       {"input_size": 224, "width_mult": 0.50, "use_se": True,  "attn_type": "ca",          "group": "proposal", "note": "83.9K + Coordinate Attention at Stage 3"},
    "juformer_x_silu":     {"input_size": 224, "width_mult": 0.50, "use_se": False, "act_type": "silu",         "group": "proposal", "note": "83.9K + SiLU activation in CNN path"},
    "juformer_x_avgmax":   {"input_size": 224, "width_mult": 0.50, "use_se": False, "pool_type": "avgmax",      "group": "proposal", "note": "83.9K + Dual Avg+Max pooling head"},
    "juformer_x_gem":      {"input_size": 224, "width_mult": 0.50, "use_se": False, "pool_type": "gem",         "group": "proposal", "note": "83.9K + Learnable GeM pooling head (+1 param)"},
    "juformer_x_mshead":   {"input_size": 224, "width_mult": 0.50, "use_se": False, "multi_scale_head": True,   "group": "proposal", "note": "83.9K + Multi-scale head (Stage 2 + Stage 3)"},
    "juformer_x_drop":     {"input_size": 224, "width_mult": 0.50, "use_se": False, "head_dropout": 0.2,        "group": "proposal", "note": "83.9K + Classifier dropout p=0.2"},
    "juformer_x_stem_ms":  {"input_size": 224, "width_mult": 0.50, "use_se": False, "stem_type": "deep",        "group": "proposal", "note": "83.9K + 2-layer enhanced stem"},
    "juformer_x_expand6":  {"input_size": 224, "width_mult": 0.50, "use_se": False, "early_expand_ratio": 6,    "group": "proposal", "note": "83.9K + Expand ratio 6 in Stage 1/2"},
}

DEFAULT_VARIANT = "juformer"


def list_ablation_groups() -> Dict[str, List[str]]:
    """Return variant names grouped by experiment purpose."""
    groups: Dict[str, List[str]] = {}
    for name, cfg in MODEL_CONFIGS.items():
        g = cfg.get("group", "other")
        groups.setdefault(g, []).append(name)
    return groups


# ============================================================
# Utility
# ============================================================

def _round_ch(c: float, divisor: int = 8) -> int:
    return int(math.ceil(c / divisor) * divisor)


def _make_act(act_type: str = "relu") -> nn.Module:
    if act_type == "silu":
        return nn.SiLU(inplace=True)
    if act_type == "gelu":
        return nn.GELU()
    return nn.ReLU(inplace=True)


def _cbr(in_ch: int, out_ch: int, k: int = 1, s: int = 1, g: int = 1,
         act_type: str = "relu") -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=k,
            stride=s,
            padding=k // 2,
            groups=g,
            bias=False,
        ),
        nn.BatchNorm2d(out_ch),
        _make_act(act_type),
    )


# ============================================================
# Deterministic GAP helper & Pooling heads
# ============================================================

class _GAPFull(nn.Module):
    """Global Average Pool → (B, C, 1, 1) — deterministic."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=[2, 3], keepdim=True)


class AvgMaxPool2d(nn.Module):
    """Dual Global Average + Global Max pooling → (B, 2C, 1, 1)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_p = x.mean(dim=[2, 3], keepdim=True)
        max_p = x.amax(dim=[2, 3], keepdim=True)
        return torch.cat([avg_p, max_p], dim=1)


class GeMPool2d(nn.Module):
    """Generalized Mean Pooling (learnable exponent p, +1 parameter)."""
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=1.0, max=6.0)
        return x.clamp(min=self.eps).pow(p).mean(dim=[2, 3], keepdim=True).pow(1.0 / p)


# ============================================================
# DropPath
# ============================================================

class DropPath(nn.Module):
    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.bernoulli(torch.full(shape, keep, device=x.device))
        return x * mask / keep


# ============================================================
# Attention Blocks: SE (default), Coordinate Attention, CBAM-lite
# ============================================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel recalibration (reduction=4)."""

    def __init__(self, channels: int, reduction: int = 4, act_type: str = "relu"):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.gap = _GAPFull()
        self.fc1 = nn.Conv2d(channels, hidden, 1, bias=True)
        self.act = _make_act(act_type)
        self.fc2 = nn.Conv2d(hidden, channels, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.gap(x)
        w = self.act(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class CoordAttBlock(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021) — preserves H/W defect location."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.SiLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(mid, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)                    # (B, C, H, 1)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # (B, C, W, 1)
        y = torch.cat([x_h, x_w], dim=2)                    # (B, C, H+W, 1)
        y = self.act(self.bn1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)
        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        return x * a_h * a_w


class SpatialAttnBlock(nn.Module):
    """Pure 7x7 spatial attention (avg+max across channels) — no redundant SE."""

    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.amax(dim=1, keepdim=True)
        sp_w = torch.sigmoid(self.spatial(torch.cat([avg_out, max_out], dim=1)))
        return x * sp_w


class CBAMLiteBlock(nn.Module):
    """SE channel attention + 7x7 spatial attention for localized surface defects."""

    def __init__(self, channels: int, reduction: int = 4, act_type: str = "relu"):
        super().__init__()
        self.se = SEBlock(channels, reduction=reduction, act_type=act_type)
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.se(x)
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.amax(dim=1, keepdim=True)
        sp_w = torch.sigmoid(self.spatial(torch.cat([avg_out, max_out], dim=1)))
        return x * sp_w


# ============================================================
# RepDWConv — RepVGG-style depthwise conv (3x3 and 5x5 variants)
# ============================================================

class _KernelProxy:
    """Minimal Conv2d proxy for BN fusion."""
    def __init__(self, weight, stride, padding, groups):
        self.weight = weight
        self.stride = stride
        self.padding = padding
        self.groups = groups


def _fuse_conv_bn_weights(weight: torch.Tensor, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    mean, var, gamma, beta, eps = (
        bn.running_mean, bn.running_var, bn.weight, bn.bias, bn.eps
    )
    std = (var + eps).sqrt()
    t = (gamma / std).reshape(-1, 1, 1, 1)
    return weight * t, beta - mean * gamma / std


class RepDWConv(nn.Module):
    """
    RepVGG-style 3×3 Depthwise Conv for zero-overhead edge deployment.

    Train mode: parallel 3×3 DWConv + 1×1 DWConv + Identity BN (when stride=1).
    Deploy mode: call `reparameterize()` to analytically fuse into 1 single 3×3 DWConv + bias.
    """

    def __init__(self, channels: int, stride: int = 1, act_type: str = "relu"):
        super().__init__()
        self.channels = channels
        self.stride = stride

        self.dw3 = nn.Conv2d(
            channels, channels, 3,
            stride=stride, padding=1,
            groups=channels, bias=False,
        )
        self.bn3 = nn.BatchNorm2d(channels)

        self.dw1 = nn.Conv2d(
            channels, channels, 1,
            stride=stride, padding=0,
            groups=channels, bias=False,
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
        """Fuse all branches into a single 3×3 DWConv + bias."""
        if self._fused is not None:
            return

        k3, b3 = self._fuse_branch(self.dw3, self.bn3)
        k1, b1 = self._fuse_1x1(self.dw1, self.bn1)
        kid, bid = self._fuse_identity()

        fused_k = k3 + k1 + kid
        fused_b = b3 + b1 + bid

        fused = nn.Conv2d(
            self.channels, self.channels, 3,
            stride=self.stride, padding=1,
            groups=self.channels, bias=True,
        ).to(device=fused_k.device, dtype=fused_k.dtype)
        fused.weight.data.copy_(fused_k)
        fused.bias.data.copy_(fused_b)

        self._fused = fused

        del self.dw3, self.bn3, self.dw1, self.bn1
        if self.bn_id is not None:
            del self.bn_id
            self.bn_id = None

    def _fuse_branch(self, conv, bn):
        return _fuse_conv_bn_weights(conv.weight, bn)

    def _fuse_1x1(self, conv, bn):
        k3 = F.pad(conv.weight, [1, 1, 1, 1])
        return self._fuse_branch(
            _KernelProxy(k3, conv.stride, conv.padding, conv.groups), bn
        )

    def _fuse_identity(self):
        if self.bn_id is None:
            dev = self.dw3.weight.device if hasattr(self, "dw3") else self._fused.weight.device
            dtype = self.dw3.weight.dtype if hasattr(self, "dw3") else self._fused.weight.dtype
            return (
                torch.zeros(self.channels, 1, 3, 3, device=dev, dtype=dtype),
                torch.zeros(self.channels, device=dev, dtype=dtype),
            )
        k = torch.zeros(self.channels, 1, 3, 3, device=self.bn_id.weight.device, dtype=self.bn_id.weight.dtype)
        k[:, 0, 1, 1] = 1.0
        return _fuse_conv_bn_weights(k, self.bn_id)


class RepDWConv5x5(nn.Module):
    """
    Re-parameterizable 5×5 Depthwise Conv for TinyTokenMixer (zero deploy overhead).

    Modes:
      - `full=False` (multi-scale): 5×5 DW + 3×3 DW → fuses into 1 single 5×5 DWConv
      - `full=True`  (full rep):    5×5 DW + 3×3 DW + 1×1 DW + Identity → fuses into 1 single 5×5 DWConv
    """

    def __init__(self, channels: int, full: bool = True):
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
        fused_k = k5 + k3
        fused_b = b5 + b3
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
    """Ablation A1/A5: static 3×3 DWConv without multi-branch re-parameterization."""

    def __init__(self, channels: int, stride: int = 1, act_type: str = "relu"):
        super().__init__()
        self.dw = _cbr(channels, channels, k=3, s=stride, g=channels, act_type=act_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dw(x)


# ============================================================
# TinyTokenMixer & StarTokenMixer
# ============================================================

class TinyTokenMixer(nn.Module):
    """MetaFormer-style lightweight convolutional token mixer."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dw_type: str = "plain",      # "plain" | "rep_ms5" | "rep_full5"
        gate_type: str = "channel",  # "channel" | "spatial" | "none"
        use_residual: bool = False,
    ):
        super().__init__()
        hidden = max(channels // 2, 8)
        self.dw_type = dw_type
        self.gate_type = gate_type
        self.use_residual = use_residual

        self.norm = nn.GroupNorm(1, channels)

        if dw_type == "rep_ms5":
            self.dwconv = RepDWConv5x5(channels, full=False)
            self.dwbn = nn.Identity()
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
            # Lightweight spatial gate: keeps defect coordinates (H, W) intact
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
        x = self.dwbn(self.dwconv(x))
        x = self.act(x)
        x = self.pw1bn(self.pw1(x))
        x = self.act(x)
        x = self.pw2bn(self.pw2(x))
        if self.gate is not None:
            x = x * self.gate(x)
        if self.use_residual:
            x = x + residual
        return x


class StarTokenMixer(nn.Module):
    """Star-operation lightweight token mixer (implicit high-dim feature interaction)."""

    def __init__(self, channels: int, kernel_size: int = 5):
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
        out = self.proj_bn(self.proj(out))
        return out + residual


# ============================================================
# Hybrid Block
# ============================================================

class EdgeJuFormerBlock(nn.Module):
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
    ):
        super().__init__()
        hidden = in_ch * expand_ratio
        self.use_res = (stride == 1 and in_ch == out_ch)

        self.expand = _cbr(in_ch, hidden, k=1, act_type=act_type)

        use_static_dw = ablation_mode in ("no_repdw", "baseline")
        if use_static_dw:
            self.dynamic_dw: nn.Module = _StaticDWConv(hidden, stride=1, act_type=act_type)
        else:
            self.dynamic_dw = RepDWConv(hidden, stride=1, act_type=act_type)

        if stride == 2:
            self.downsample: nn.Module = _cbr(hidden, hidden, k=3, s=2, g=hidden, act_type=act_type)
        else:
            self.downsample = nn.Identity()

        disable_token = ablation_mode in ("no_token", "cnn_only", "baseline")
        if not use_token or disable_token:
            self.token: nn.Module = nn.Identity()
        elif ttm_type == "star":
            self.token = StarTokenMixer(hidden, kernel_size=ttm_kernel)
        else:
            self.token = TinyTokenMixer(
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


# ============================================================
# Model
# ============================================================

class EdgeJuFormer(nn.Module):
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
    ):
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

        # Stem
        if stem_type == "deep":
            self.stem: nn.Module = nn.Sequential(
                nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c1),
                _make_act(act_type),
                RepDWConv(c1, stride=1, act_type=act_type),
                _cbr(c1, c1, k=1, s=1, act_type=act_type),
            )
        else:
            self.stem = _cbr(3, c1, k=3, s=2, act_type=act_type)

        # Stage 1 (56×56)
        self.stage1 = EdgeJuFormerBlock(
            c1, c2, stride=2,
            expand_ratio=early_expand_ratio,
            use_token=(1 in token_stages),
            use_se=False,
            **blk_kw,
        )

        # Stage 2 (28×28) — keep single block unwrapped when stage2_blocks==1 for exact checkpoint compatibility
        s2_first = EdgeJuFormerBlock(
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
                s2_list.append(EdgeJuFormerBlock(
                    c3, c3, stride=1,
                    expand_ratio=early_expand_ratio,
                    use_token=(2 in token_stages),
                    use_se=False,
                    drop_path=drop_path * 0.5,
                    **blk_kw,
                ))
            self.stage2 = nn.Sequential(*s2_list)

        # Stage 3 (14×14)
        s3a_token = (3 in token_stages)
        s3b_token = (3 in token_stages) or ("3b" in token_stages)
        s3_list = [
            EdgeJuFormerBlock(
                c3, c4, stride=2,
                use_token=s3a_token,
                use_se=use_se,
                **blk_kw,
            )
        ]
        for idx in range(1, stage3_blocks):
            dp = drop_path * (idx / max(stage3_blocks - 1, 1))
            s3_list.append(EdgeJuFormerBlock(
                c4, c4, stride=1,
                use_token=s3b_token,
                use_se=use_se,
                drop_path=dp,
                **blk_kw,
            ))
        self.stage3 = nn.Sequential(*s3_list)

        # Head & Pooling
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
        feat = self.head_drop(feat)
        return self.classifier(feat)

    def reparameterize(self) -> None:
        """Fuse all RepDWConv and RepDWConv5x5 modules into single deployable convolutions."""
        for m in self.modules():
            if isinstance(m, (RepDWConv, RepDWConv5x5)):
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
        return f"EdgeJuFormer(params={p:,}, size={p * 4 / 1024:.1f} KB)"


# ============================================================
# Factory & build_model (required by model registry)
# ============================================================

def edgejuformer(num_classes: int = 5) -> EdgeJuFormer:
    return EdgeJuFormer(num_classes=num_classes, width_mult=0.5, use_se=False)


def edgejuformer_s(num_classes: int = 5) -> EdgeJuFormer:
    return EdgeJuFormer(num_classes=num_classes, width_mult=0.75, use_se=False)


def edgejuformer_l(num_classes: int = 5) -> EdgeJuFormer:
    return EdgeJuFormer(num_classes=num_classes, width_mult=1.0, use_se=False)


def edgejuformer_xs(num_classes: int = 5) -> EdgeJuFormer:
    return EdgeJuFormer(num_classes=num_classes, width_mult=0.5, use_se=True)


def build_model(
    name: str = "juformer",
    num_classes: int = 5,
    in_channels: int = 3,
    pretrained: bool = False,  # accepted for uniform CLI compatibility (trained from scratch)
    **kwargs,
) -> EdgeJuFormer:
    cfg = MODEL_CONFIGS.get(name)
    if cfg is None:
        raise ValueError(
            f"Unknown variant '{name}'. Choose from: {list(MODEL_CONFIGS)}"
        )

    model = EdgeJuFormer(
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
    print("-" * 100)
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
