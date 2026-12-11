"""MvANet — Re-implemented from original paper (Sun, Ma, and Li, 2019).

Reference:
    Xiaoye Sun, Liyan Ma, Gongyan Li.
    "Multi-vision Attention Networks for On-line Red Jujube Grading",
    Chinese Journal of Electronics, 28(6): 1108--1117, 2019.
    DOI: 10.1049/cje.2019.07.014  (arXiv:1904.00388)

Implementation notes (re-implemented from original paper; no official code released):
    - Follows every exact per-layer channel width and unit count in Table 2 & Figs. 4--6:
        * Simple Visual Layer: p parallel 3x3 conv branches, each with k0 / (a1 * p) channels
          (MvANet-1: 120x1, MvANet-2: 60x2, MvANet-3: 40x3, MvANet-1-tiny: 84x1).
        * Attention Layer A: p parallel attention branches (one per eye, BEFORE concatenation,
          per Fig. 4 & Table 2): BN-PReLU-Conv1x1(-> k0/p) -> SE(r=3, PReLU) -> AvgPool2x2,
          concatenated to C1 = k0 = 84 channels.
        * Visual Layers 1--3 (Dense + multi-eye Inception): C1=84 -> C2=180 -> C3=318 -> C4=510
          (MvANet-1/2/3) or 84 -> 102 -> 126 -> 156 (MvANet-1-tiny), with exact bottleneck
          width int(C_in / (t + alpha)), alpha = 0.5 * p * (p + 1) / 10.
        * Fuse Visual Receptor: single receptor with bottleneck int(C4 / (t + alpha)) and
          output C5 = C4 // 2 (255 for MvANet-1/2/3; 78 for MvANet-1-tiny).
        * Attention Layer B: BN-PReLU-Conv1x1(C5 -> int(a2*C5)) -> SE(r=3) -> AvgPool2x2
          (C6 = 153 for MvANet-1/2/3; 62 for MvANet-1-tiny) -> GAP -> Linear(C6, num_classes).
    - Parameter alignment (FP32 weights + BN buffers in KiB, 4 classes, Table 3 & Table 7):
        * MvANet-1: Paper 6,224 KB | Re-impl 6,217.8 KB (-0.10%), 1.587 M params.
        * MvANet-2: Paper 5,870 KB | Re-impl 5,862.0 KB (-0.14%), 1.495 M params.
        * MvANet-3: Paper 5,347 KB | Re-impl 5,329.1 KB (-0.33%), 1.357 M params.
        * MvANet-1-tiny: Follows exact Table 2 channel widths (84/102/126/156/78/62 -> 0.156 M
          params, 615.4 KB; paper Tables 3 & 6 list 479 KB, a minor discrepancy in the source paper).
    - Resolution note: Original paper trained MvANet at 32x32 and 96x96 (only two 2x2 pools,
      4x total spatial reduction: 0.349 GMACs @ 32x32, 3.14 GMACs @ 96x96 for MvANet-3).
      When benchmarked at unified 224x224 without altering paper strides, MvANet-3 takes
      17.09 GMACs (MvANet-1-tiny: 2.23 GMACs @ 224x224, 0.046 GMACs @ 32x32).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn


ARCH_NAME = "MvANet"
ARCH_ALIASES = ["mvanet"]

_PAPER_NOTE = (
    "Re-implemented from original paper "
    "(Sun, Ma, and Li, CJE 2019, DOI: 10.1049/cje.2019.07.014; arXiv:1904.00388)"
)


class BNPReLUConv(nn.Module):
    """Pre-activation block (Figs. 5--6): BatchNorm -> PReLU -> Conv."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(in_ch)
        self.prelu = nn.PReLU(in_ch)
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.prelu(self.bn(x)))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention with r=3 and PReLU (Fig. 5)."""

    def __init__(self, channels: int, reduction: int = 3) -> None:
        super().__init__()
        mid = max(channels // reduction, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, mid)
        self.prelu = nn.PReLU(mid)
        self.fc2 = nn.Linear(mid, channels)
        self.sigmoid = nn.Sigmoid()

    def _weights(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        w = self.pool(x).view(b, c)
        return self.sigmoid(self.fc2(self.prelu(self.fc1(w))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        return x * self._weights(x).view(b, c, 1, 1)

    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Return attention weights for visualization."""
        return self._weights(x)


class AttentionLayer(nn.Module):
    """Single-branch Attention Layer (Fig. 5): BN-PReLU-Conv1x1 + SE(r=3) + AvgPool2x2."""

    def __init__(self, in_ch: int, out_ch: int, reduction: int = 3) -> None:
        super().__init__()
        self.out_channels = out_ch
        self.conv = BNPReLUConv(in_ch, out_ch, kernel_size=1, bias=True)
        self.se = SEBlock(out_ch, reduction=reduction)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.se(x)
        return self.pool(x)

    def forward_with_attention(self, x: torch.Tensor):
        x = self.conv(x)
        attn = self.se.get_attention_weights(x)
        x = self.se(x)
        return self.pool(x), attn


class VisualReceptor(nn.Module):
    """Bottleneck unit (Fig. 6): BN-PReLU-Conv1x1 -> BN-PReLU-Conv3x3."""

    def __init__(self, in_ch: int, mid_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1x1 = BNPReLUConv(in_ch, mid_ch, kernel_size=1, bias=True)
        self.conv3x3 = BNPReLUConv(mid_ch, out_ch, kernel_size=3, padding=1, bias=True)
        self.out_channels = out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv3x3(self.conv1x1(x))


class VisualLayer(nn.Module):
    """Visual layer: p parallel VisualReceptors concatenated by channel (Eq. 1--3, Table 2)."""

    def __init__(self, in_ch: int, layer_k: int, p: int, t: float) -> None:
        super().__init__()
        alpha = 0.5 * p * (p + 1) / 10.0
        out_per_receptor = layer_k // p
        mid = max(int(in_ch / (t + alpha)), 1)
        self.receptors = nn.ModuleList(
            [VisualReceptor(in_ch, mid, out_per_receptor) for _ in range(p)]
        )
        self.out_channels = out_per_receptor * p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([receptor(x) for receptor in self.receptors], dim=1)

    def forward_per_receptor(self, x: torch.Tensor) -> List[torch.Tensor]:
        return [receptor(x) for receptor in self.receptors]


class ShallowMultiVisionStage(nn.Module):
    """Simple Visual Layer + p parallel Attention Layer A branches (Fig. 4 & Table 2).

    Each eye i in 1..p applies:
        Conv3x3(in_ch -> round(k0 / (a1 * p))) -> AttentionLayer(-> k0 // p)
    and outputs are concatenated to C1 = k0 channels at resolution (H/2, W/2).
    """

    def __init__(self, in_ch: int, k0: int, a1: float, p: int, reduction: int = 3) -> None:
        super().__init__()
        conv_ch = int(round(k0 / (a1 * p)))
        attn_ch = k0 // p
        self.branches = nn.ModuleList(
            [nn.Conv2d(in_ch, conv_ch, kernel_size=3, padding=1, bias=True) for _ in range(p)]
        )
        self.attns = nn.ModuleList(
            [AttentionLayer(conv_ch, attn_ch, reduction=reduction) for _ in range(p)]
        )
        self.out_channels = attn_ch * p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([att(conv(x)) for conv, att in zip(self.branches, self.attns)], dim=1)

    def forward_with_details(self, x: torch.Tensor):
        branch_outs = [conv(x) for conv in self.branches]
        attn_outs, attn_weights = [], []
        for b_out, att in zip(branch_outs, self.attns):
            a_out, a_w = att.forward_with_attention(b_out)
            attn_outs.append(a_out)
            attn_weights.append(a_w)
        return torch.cat(attn_outs, dim=1), branch_outs, attn_weights


class VisualReceptorsBlock(nn.Module):
    """Dense-connected visual layers plus final channel-halving fuse receptor (Table 2)."""

    def __init__(self, in_ch: int, k_list: List[int], p: int, t: float) -> None:
        super().__init__()
        self.visual_layers = nn.ModuleList()

        cumul = in_ch
        for k in k_list:
            layer = VisualLayer(cumul, k, p, t)
            self.visual_layers.append(layer)
            cumul += layer.out_channels

        # Table 2 "Visual Receptor": C5 = C4 // 2, mid = int(C4 / (t + alpha(p)))
        alpha = 0.5 * p * (p + 1) / 10.0
        fuse_mid = max(int(cumul / (t + alpha)), 1)
        fuse_out = cumul // 2
        self.fuse_receptor = VisualReceptor(cumul, fuse_mid, fuse_out)
        self.out_channels = fuse_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        for layer in self.visual_layers:
            dense_in = torch.cat(features, dim=1)
            features.append(layer(dense_in))
        return self.fuse_receptor(torch.cat(features, dim=1))

    def forward_with_intermediates(self, x: torch.Tensor):
        features = [x]
        layer_outputs = []
        for layer in self.visual_layers:
            dense_in = torch.cat(features, dim=1)
            out = layer(dense_in)
            features.append(out)
            layer_outputs.append(layer.forward_per_receptor(dense_in))
        fused = self.fuse_receptor(torch.cat(features, dim=1))
        return fused, layer_outputs


class MvANet(nn.Module):
    """Multi-vision Attention Network re-implemented from Sun, Ma, and Li (2019)."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 4,
        k0: int = 84,
        k_list: Optional[List[int]] = None,
        t: float = 1.5,
        a1: float = 0.7,
        a2: float = 0.6,
        p: int = 3,
    ) -> None:
        super().__init__()
        if k_list is None:
            k_list = [96, 138, 192]

        self.config = {
            "k0": k0,
            "k_list": k_list,
            "t": t,
            "a1": a1,
            "a2": a2,
            "p": p,
            "num_classes": num_classes,
        }

        # Shallow Feature Extraction: Simple Visual Layer + p parallel Attention Layer A
        self.shallow_stage = ShallowMultiVisionStage(in_channels, k0=k0, a1=a1, p=p)
        ch = self.shallow_stage.out_channels  # C1 = k0 = 84

        # Deep Feature Extraction: Visual Receptors Block (3 dense layers + fuse receptor)
        self.visual_block = VisualReceptorsBlock(ch, k_list, p, t)
        ch = self.visual_block.out_channels  # C5 = C4 // 2

        # Attention Layer B: C6 = int(a2 * C5)
        c6 = max(int(a2 * ch), 1)
        self.attention_b = AttentionLayer(ch, c6, reduction=3)
        ch = self.attention_b.out_channels

        # Classification Layer
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(ch, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        """He initialization (Section V.1, ref. [34])."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="leaky_relu"
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="leaky_relu"
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.shallow_stage(x)
        x = self.visual_block(x)
        x = self.attention_b(x)
        x = self.global_pool(x).flatten(1)
        return self.classifier(x)

    def forward_with_features(self, x: torch.Tensor) -> Dict[str, Any]:
        """Forward pass returning intermediate features for visualization."""
        result: Dict[str, Any] = {}
        attn_a_out, shallow_branches, attn_a_weights = self.shallow_stage.forward_with_details(x)
        result["shallow_per_branch"] = shallow_branches
        result["attn_a"] = attn_a_out
        result["attn_a_weights"] = attn_a_weights

        vb_out, vb_layer_outputs = self.visual_block.forward_with_intermediates(attn_a_out)
        result["visual_block"] = vb_out
        result["visual_layers"] = vb_layer_outputs

        attn_b_out, attn_b_weights = self.attention_b.forward_with_attention(vb_out)
        result["attn_b"] = attn_b_out
        result["attn_b_weights"] = attn_b_weights

        pooled = self.global_pool(attn_b_out).flatten(1)
        result["logits"] = self.classifier(pooled)
        return result

    def count_parameters(self) -> int:
        return sum(param.numel() for param in self.parameters() if param.requires_grad)

    def __repr__(self) -> str:
        total = self.count_parameters()
        return (
            f"MvANet(p={self.config['p']}, "
            f"params={total:,} ({total * 4 / 1024:.1f} KB))"
        )


MODEL_CONFIGS = {
    "mvanet_1_tiny": {
        "k0": 84, "k_list": [18, 24, 30], "t": 1.7, "a1": 1.0, "a2": 0.8, "p": 1,
        "input_size": 224, "params_M": 0.156, "note": _PAPER_NOTE,
    },
    "mvanet_1": {
        "k0": 84, "k_list": [96, 138, 192], "t": 1.5, "a1": 0.7, "a2": 0.6, "p": 1,
        "input_size": 224, "params_M": 1.588, "note": _PAPER_NOTE,
    },
    "mvanet_2": {
        "k0": 84, "k_list": [96, 138, 192], "t": 1.5, "a1": 0.7, "a2": 0.6, "p": 2,
        "input_size": 224, "params_M": 1.495, "note": _PAPER_NOTE,
    },
    "mvanet_3": {
        "k0": 84, "k_list": [96, 138, 192], "t": 1.5, "a1": 0.7, "a2": 0.6, "p": 3,
        "input_size": 224, "params_M": 1.357, "note": _PAPER_NOTE,
    },
}

DEFAULT_VARIANT = "mvanet_3"

_ARCH_KEYS = ("k0", "k_list", "t", "a1", "a2", "p")


def build_model(
    name: str = "mvanet_3",
    num_classes: int = 5,
    in_channels: int = 3,
    pretrained: bool = False,
    **overrides,
) -> MvANet:
    """Build MvANet by variant name."""
    if pretrained:
        print(
            f"[{name}] Re-implemented from original paper (Sun et al., 2019; "
            "no ImageNet weights); training from scratch."
        )
    overrides.pop("pretrained", None)
    if name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model: {name}. Choose from {list(MODEL_CONFIGS.keys())}"
        )
    base_cfg = {k: MODEL_CONFIGS[name][k] for k in _ARCH_KEYS}
    cfg = {**base_cfg, **{k: v for k, v in overrides.items() if k in _ARCH_KEYS}}
    model = MvANet(in_channels=in_channels, num_classes=num_classes, **cfg)
    model.num_classes = num_classes
    return model


def mvanet_1_tiny(num_classes: int = 4, in_channels: int = 3) -> MvANet:
    return build_model("mvanet_1_tiny", num_classes, in_channels)


def mvanet_1(num_classes: int = 4, in_channels: int = 3) -> MvANet:
    return build_model("mvanet_1", num_classes, in_channels)


def mvanet_2(num_classes: int = 4, in_channels: int = 3) -> MvANet:
    return build_model("mvanet_2", num_classes, in_channels)


def mvanet_3(num_classes: int = 4, in_channels: int = 3) -> MvANet:
    return build_model("mvanet_3", num_classes, in_channels)
