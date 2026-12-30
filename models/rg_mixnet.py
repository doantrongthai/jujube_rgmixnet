"""RG-MixNet — Re-parameterized Gated Mixer Network.

Ultra-lightweight convolutional mixer network (83.9 K deployed parameters,
60.5 M FLOPs / 0.0302 GMACs) for real-time postharvest jujube defect
classification on embedded edge hardware.

Core Modules
------------
1. MRDW (Multi-Branch Re-parameterized Depthwise):
   - Training: parallel 3x3 DWConv + BN, 1x1 DWConv + BN, and Identity BN (stride=1).
   - Deployment: analytically folded via ``reparameterize()`` into a single
     3x3 DWConv + bias with zero inference branching overhead.
   - Always executes at stride=1 ahead of a dedicated stride-2 depthwise
     downsampler so all three branches are retained across stage transitions.

2. GCM (Gated Convolutional Mixer):
   - Placed at deep 14x14 semantic resolution (Stage 3 and stride-1 Refiner):
     GroupNorm(1) -> 5x5 DWConv -> BN -> GELU -> 1x1 Bottleneck MLP
     (C -> C/2 -> C) -> embedded GAP Sigmoid Channel Gate.
   - Eliminates redundant external SE blocks after projection.

Paper Variants (Table 6 Ablations)
----------------------------------
- Full model   : ``rg_mixnet`` (alias: ``juformer``)
- Component    : ``rg_mixnet_plain``, ``rg_mixnet_no_gcm``, ``rg_mixnet_no_gate``,
                 ``rg_mixnet_no_mrdw``, ``rg_mixnet_plus_se``
- Placement    : ``rg_mixnet_gcm_s2``, ``rg_mixnet_gcm_refiner``,
                 ``rg_mixnet_gcm_s23``, ``rg_mixnet_gcm_all``
- Width scale  : ``rg_mixnet_w075``, ``rg_mixnet_w100``

Backward Compatibility
----------------------
All PyTorch module attribute names and legacy checkpoint variant keys
(``juformer``, ``juformer_a*``, ``juformer_p_*``, ``juformer_s/l``) are
preserved so every archived ``.pth`` checkpoint loads with ``strict=True``.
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

ARCH_NAME = "rg_mixnet"
ARCH_ALIASES = ["rgmixnet", "RG-MixNet", "juformer"]
DEFAULT_VARIANT = "rg_mixnet"

# Canonical variants matching the manuscript (Table 4 & Table 6)
MODEL_CONFIGS: Dict[str, Dict] = {
    # -- Proposed model (83.9 K deploy, 60.5 M FLOPs) --
    "rg_mixnet": {
        "input_size": 224, "params_M": 0.084, "width_mult": 0.50, "use_se": False,
        "group": "full", "note": "RG-MixNet (full: MRDW + GCM@14x14, 0.50x width)",
    },

    # -- Component ablations --
    "rg_mixnet_plain": {
        "input_size": 224, "params_M": 0.026, "width_mult": 0.50, "use_se": False,
        "ablation": "baseline", "group": "component",
        "note": "Plain inverted residual (no MRDW, no GCM)",
    },
    "rg_mixnet_no_gcm": {
        "input_size": 224, "params_M": 0.025, "width_mult": 0.50, "use_se": False,
        "ablation": "no_token", "group": "component",
        "note": "Without GCM (CNN backbone only)",
    },
    "rg_mixnet_no_gate": {
        "input_size": 224, "params_M": 0.058, "width_mult": 0.50, "use_se": False,
        "gcm_gate": "none", "group": "component",
        "note": "Without GCM channel gate",
    },
    "rg_mixnet_no_mrdw": {
        "input_size": 224, "params_M": 0.084, "width_mult": 0.50, "use_se": False,
        "ablation": "no_repdw", "group": "component",
        "note": "Static 3x3 depthwise (no MRDW)",
    },
    "rg_mixnet_plus_se": {
        "input_size": 224, "params_M": 0.085, "width_mult": 0.50, "use_se": True,
        "group": "component",
        "note": "With additional external SE at Stage 3",
    },

    # -- GCM stage-placement ablations --
    "rg_mixnet_gcm_s2": {
        "input_size": 224, "params_M": 0.036, "width_mult": 0.50, "use_se": False,
        "token_stages": (2,), "group": "placement",
        "note": "Move GCM to Stage 2 (28x28)",
    },
    "rg_mixnet_gcm_refiner": {
        "input_size": 224, "params_M": 0.062, "width_mult": 0.50, "use_se": False,
        "token_stages": ("3b",), "group": "placement",
        "note": "GCM in refinement block only (14x14)",
    },
    "rg_mixnet_gcm_s23": {
        "input_size": 224, "params_M": 0.094, "width_mult": 0.50, "use_se": False,
        "token_stages": (2, 3), "group": "placement",
        "note": "GCM in Stages 2 and 3 (28x28, 14x14)",
    },
    "rg_mixnet_gcm_all": {
        "input_size": 224, "params_M": 0.097, "width_mult": 0.50, "use_se": False,
        "token_stages": (1, 2, 3), "group": "placement",
        "note": "GCM in all stages (Stages 1--3)",
    },

    # -- Channel-width scaling ablations --
    "rg_mixnet_w075": {
        "input_size": 224, "params_M": 0.168, "width_mult": 0.75, "use_se": False,
        "group": "scaling", "note": "Expanded channel width (0.75x)",
    },
    "rg_mixnet_w100": {
        "input_size": 224, "params_M": 0.272, "width_mult": 1.00, "use_se": False,
        "group": "scaling", "note": "Expanded channel width (1.00x)",
    },
}

# Backward-compatible aliases for loading archived checkpoints
LEGACY_ALIASES: Dict[str, str] = {
    "juformer":        "rg_mixnet",
    "juformer_a3":     "rg_mixnet",
    "juformer_a5":     "rg_mixnet_plain",
    "juformer_a2":     "rg_mixnet_no_gcm",
    "juformer_a4":     "rg_mixnet_no_gcm",
    "juformer_a_gate": "rg_mixnet_no_gate",
    "juformer_a1":     "rg_mixnet_no_mrdw",
    "juformer_a_se":   "rg_mixnet_plus_se",
    "juformer_xs":     "rg_mixnet_plus_se",
    "juformer_p_s2":   "rg_mixnet_gcm_s2",
    "juformer_p_s3b":  "rg_mixnet_gcm_refiner",
    "juformer_p_s23":  "rg_mixnet_gcm_s23",
    "juformer_p_all":  "rg_mixnet_gcm_all",
    "juformer_s":      "rg_mixnet_w075",
    "juformer_l":      "rg_mixnet_w100",
}


def list_ablation_groups() -> Dict[str, List[str]]:
    """Return canonical variant names grouped by ablation category."""
    groups: Dict[str, List[str]] = {}
    for name, cfg in MODEL_CONFIGS.items():
        groups.setdefault(cfg.get("group", "other"), []).append(name)
    return groups


# ===========================================================================
# Common Helpers
# ===========================================================================

def _round_ch(c: float, divisor: int = 8) -> int:
    return int(math.ceil(c / divisor) * divisor)


def _cbr(
    in_ch: int,
    out_ch: int,
    k: int = 1,
    s: int = 1,
    g: int = 1,
) -> nn.Sequential:
    """Standard Conv-BatchNorm-ReLU block."""
    return nn.Sequential(
        nn.Conv2d(
            in_ch, out_ch, kernel_size=k, stride=s,
            padding=k // 2, groups=g, bias=False,
        ),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class _GAPFull(nn.Module):
    """Deterministic Global Average Pool -> (B, C, 1, 1)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=[2, 3], keepdim=True)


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


class SEBlock(nn.Module):
    """External Squeeze-and-Excitation block (used only in `rg_mixnet_plus_se`)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.gap = _GAPFull()
        self.fc1 = nn.Conv2d(channels, hidden, 1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.fc2(self.act(self.fc1(self.gap(x)))))
        return x * w


# ===========================================================================
# Module 1: MRDW — Multi-Branch Re-parameterized Depthwise
# ===========================================================================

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
    """Multi-Branch Re-parameterized Depthwise convolution (MRDW).

    Training mode:
        y = ReLU( BN3(DW3x3(x)) + BN1(DW1x1(x)) + BN_id(x) )   [stride=1]

    Deployment mode (after calling ``reparameterize()``):
        y = ReLU( FusedDW3x3(x) + bias )
    """

    def __init__(self, channels: int, stride: int = 1) -> None:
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
        self.act = nn.ReLU(inplace=True)
        self._fused: Optional[nn.Conv2d] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._fused is not None:
            return self.act(self._fused(x))
        out = self.bn3(self.dw3(x)) + self.bn1(self.dw1(x))
        if self.bn_id is not None:
            out = out + self.bn_id(x)
        return self.act(out)

    def reparameterize(self) -> None:
        """Analytically fold all training branches into a single 3x3 depthwise conv."""
        if self._fused is not None:
            return

        k3, b3 = _fuse_conv_bn_weights(self.dw3.weight, self.bn3)
        k1, b1 = _fuse_conv_bn_weights(F.pad(self.dw1.weight, [1, 1, 1, 1]), self.bn1)

        if self.bn_id is not None:
            k_dirac = torch.zeros(
                self.channels, 1, 3, 3,
                device=self.bn_id.weight.device, dtype=self.bn_id.weight.dtype,
            )
            k_dirac[:, 0, 1, 1] = 1.0
            kid, bid = _fuse_conv_bn_weights(k_dirac, self.bn_id)
        else:
            kid = torch.zeros_like(k3)
            bid = torch.zeros_like(b3)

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


class _StaticDWConv(nn.Module):
    """Static 3x3 depthwise replacement for `rg_mixnet_no_mrdw` and `rg_mixnet_plain`."""

    def __init__(self, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = _cbr(channels, channels, k=3, s=stride, g=channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dw(x)


# ===========================================================================
# Module 2: GCM — Gated Convolutional Mixer
# ===========================================================================

class GCM(nn.Module):
    """Gated Convolutional Mixer (GCM).

    Decoupled spatial token mixing and bottleneck channel mixing with an
    embedded global-average-pooled sigmoid channel gate:
        1. GroupNorm(1, C)
        2. 5x5 DWConv -> BN -> GELU
        3. 1x1 PWConv (C -> C/2) -> BN -> GELU -> 1x1 PWConv (C/2 -> C) -> BN
        4. M * Sigmoid(PWConv(C/2 -> C) <- GELU <- PWConv(C -> C/2) <- GAP(M))
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        gate_type: str = "channel",
    ) -> None:
        super().__init__()
        hidden = max(channels // 2, 8)
        self.gate_type = gate_type

        self.norm = nn.GroupNorm(1, channels)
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
        else:
            self.gate = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        x = self.act(self.dwbn(self.dwconv(x)))
        x = self.act(self.pw1bn(self.pw1(x)))
        x = self.pw2bn(self.pw2(x))
        if self.gate is not None:
            x = x * self.gate(x)
        return x


# ===========================================================================
# Stage Builder (Inverted-Bottleneck Block)
# ===========================================================================

class StageBlock(nn.Module):
    """Inverted-bottleneck block combining MRDW, optional downsampling, and GCM."""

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
        gcm_gate: str = "channel",
    ) -> None:
        super().__init__()
        hidden = in_ch * expand_ratio
        self.use_res = (stride == 1 and in_ch == out_ch)

        self.expand = _cbr(in_ch, hidden, k=1)

        if ablation_mode in ("no_repdw", "baseline"):
            self.dynamic_dw: nn.Module = _StaticDWConv(hidden, stride=1)
        else:
            self.dynamic_dw = MRDW(hidden, stride=1)

        if stride == 2:
            self.downsample: nn.Module = _cbr(hidden, hidden, k=3, s=2, g=hidden)
        else:
            self.downsample = nn.Identity()

        if not use_token or ablation_mode in ("no_token", "baseline"):
            self.token: nn.Module = nn.Identity()
        else:
            self.token = GCM(hidden, kernel_size=5, gate_type=gcm_gate)

        self.project = nn.Sequential(
            nn.Conv2d(hidden, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

        self.se: nn.Module = SEBlock(out_ch, reduction=4) if use_se else nn.Identity()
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
        width_mult: float = 0.50,
        drop_path: float = 0.1,
        use_se: bool = False,
        ablation_mode: Optional[str] = None,
        token_stages: Tuple = (3,),
        gcm_gate: str = "channel",
    ) -> None:
        super().__init__()
        c = lambda x: _round_ch(x * width_mult)
        c1, c2, c3, c4, c5 = c(16), c(24), c(40), c(64), c(96)

        blk_kw = dict(ablation_mode=ablation_mode, gcm_gate=gcm_gate)

        # Stem: 224x224x3 -> 112x112x8
        self.stem = _cbr(3, c1, k=3, s=2)

        # Stage 1: 112x112x8 -> 56x56x16 (MRDW + s=2 downsampler)
        self.stage1 = StageBlock(
            c1, c2, stride=2, use_token=(1 in token_stages), use_se=False, **blk_kw
        )

        # Stage 2: 56x56x16 -> 28x28x24 (MRDW + s=2 downsampler)
        self.stage2 = StageBlock(
            c2, c3, stride=2, use_token=(2 in token_stages), use_se=False, **blk_kw
        )

        # Stage 3 + Refiner: 28x28x24 -> 14x14x32 (MRDW + GCM)
        s3a_token = (3 in token_stages)
        s3b_token = (3 in token_stages) or ("3b" in token_stages)
        self.stage3 = nn.Sequential(
            StageBlock(c3, c4, stride=2, use_token=s3a_token, use_se=use_se, **blk_kw),
            StageBlock(
                c4, c4, stride=1, use_token=s3b_token, use_se=use_se,
                drop_path=drop_path, **blk_kw
            ),
        )

        # Classification Head: 14x14x32 -> 14x14x48 -> GAP -> Linear(48 -> C)
        self.head = _cbr(c4, c5, k=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head_drop = nn.Identity()
        self.classifier = nn.Linear(c5, num_classes)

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
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.head(x)
        feat = self.pool(x).flatten(1)
        return self.classifier(self.head_drop(feat))

    def reparameterize(self) -> None:
        """Fuse all MRDW blocks analytically for zero-overhead deployment."""
        for m in self.modules():
            if isinstance(m, MRDW):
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
# Factory & Registry Entrypoint
# ===========================================================================

def rg_mixnet(num_classes: int = 5) -> RGMixNet:
    return RGMixNet(num_classes=num_classes, width_mult=0.50, use_se=False)


def build_model(
    name: str = "rg_mixnet",
    num_classes: int = 5,
    in_channels: int = 3,
    pretrained: bool = False,
    **kwargs,
) -> RGMixNet:
    """Build RG-MixNet or any registered paper ablation variant."""
    canonical = LEGACY_ALIASES.get(name, name)
    cfg = MODEL_CONFIGS.get(canonical)
    if cfg is None:
        raise ValueError(
            f"Unknown variant '{name}'. Choose from: {list(MODEL_CONFIGS)}"
        )

    model = RGMixNet(
        num_classes=num_classes,
        width_mult=cfg.get("width_mult", 0.50),
        use_se=cfg.get("use_se", False),
        ablation_mode=cfg.get("ablation"),
        token_stages=cfg.get("token_stages", (3,)),
        gcm_gate=cfg.get("gcm_gate", "channel"),
    )

    if in_channels != 3:
        old = model.stem[0]
        model.stem[0] = nn.Conv2d(
            in_channels, old.out_channels,
            kernel_size=old.kernel_size, stride=old.stride,
            padding=old.padding, bias=False,
        )

    model.num_classes = num_classes
    return model


if __name__ == "__main__":
    x = torch.randn(2, 3, 224, 224)
    print(f"{'Variant':<24} {'Group':<10} {'Train':>9} {'Deploy':>9} {'MaxDiff':>10}  Note")
    print("-" * 102)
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
        print(f"{name:<24} {cfg['group']:<10} {p_tr:>9,} {p_dp:>9,} {diff:>10.2e}  {cfg['note']}")
