"""JujubeNet — Re-implemented from original paper (Jiang et al., 2023).

Reference:
    Lian Jiang, Bin Yuan, Wenhao Ma, Yuxin Wang.
    "JujubeNet: A high-precision lightweight jujube surface defect classification
    network with an utilization of jujube defect target features",
    Frontiers in Plant Science, 13: 1108437, 2023.
    DOI: 10.3389/fpls.2022.1108437

Implementation notes (re-implemented from original paper; no official code released):
    - Backbone: ConvNeXt-Tiny hierarchy with depths=[3, 3, 9, 3], dims=[96, 192, 384, 768],
      4x4 stride-4 Stem, and 2x2 stride-2 LayerNorm DownSample layers (Fig. 3, Fig. 7).
    - MDC Block (Section 3.4, Fig. 4): 7x7 DWConv -> LayerNorm -> 50/50 channel split:
        * Left branch (WideResNet-style DW): GELU -> 3x3 DWConv -> BN -> GELU -> 3x3 DWConv
        * Right branch (ConvNeXt inverted bottleneck): 1x1 Conv (C/2 -> 2C) -> GELU -> 1x1 Conv (2C -> C/2)
      Concat -> BN -> GELU -> DropPath -> Residual Add.
    - CBAM (Section 3.5, Fig. 5, Fig. 6C, Fig. 7): r=16 channel attention + 7x7 spatial
      attention embedded per winning scheme (c) after Stem and after each DownSample.
    - Complexity alignment (224x224, 6 classes):
        * Paper Table 1 & Table 4: 8.5 M params (8.4 M w/o CBAM), 43.7 GFLOPs @ B=32
          (= 1.366 GMACs/image; ConvNeXt-Tiny baseline = 142.6 G @ B=32 = 4.456 GMACs/image).
        * This re-implementation: 8.546 M params (8.448 M w/o CBAM), 1.380 GMACs (ptflops) /
          1.378 GMACs (thop) / 1.353 GMACs (pure Conv+Linear) — within +0.5% params & +1.0% MACs.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn


ARCH_NAME = "jujubenet"
ARCH_ALIASES = ["JujubeNet"]
DEFAULT_VARIANT = "jujubenet"
MODEL_CONFIGS = {
    "jujubenet": {
        "input_size": 224,
        "params_M": 8.546,
        "note": "Re-implemented from original paper (Jiang et al., Frontiers in Plant Science 2023, DOI: 10.3389/fpls.2022.1108437)",
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor = torch.floor(random_tensor + keep_prob)
    return x / keep_prob * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


# ---------------------------------------------------------------------------
# CBAM — Convolutional Block Attention Module (Woo et al., ECCV 2018; Fig. 5)
# ---------------------------------------------------------------------------

class ChannelAttention(nn.Module):
    def __init__(self, in_channels: int, reduction_ratio: int = 16) -> None:
        super().__init__()
        mid = max(in_channels // reduction_ratio, 1)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, in_channels, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.shared_mlp(x.mean(dim=(2, 3), keepdim=True))
        max_out = self.shared_mlp(x.amax(dim=(2, 3), keepdim=True))
        scale = torch.sigmoid(avg_out + max_out)
        return x * scale


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.amax(dim=1, keepdim=True)
        scale = torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * scale


class CBAM(nn.Module):
    def __init__(self, in_channels: int, reduction_ratio: int = 16, spatial_kernel: int = 7) -> None:
        super().__init__()
        self.channel_att = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_att = SpatialAttention(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


# ---------------------------------------------------------------------------
# MDC Block — Multi-branching Depthwise separable Convolution block (Fig. 4)
# ---------------------------------------------------------------------------

class MDCBlock(nn.Module):
    """MDC block following Section 3.4 & Fig. 4 of Jiang et al. (2023)."""

    def __init__(
        self,
        dim: int,
        drop_path_rate: float = 0.0,
        kernel_size: int = 7,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        half = dim // 2
        pad = kernel_size // 2

        self.stem_dw = nn.Conv2d(dim, dim, kernel_size, padding=pad, groups=dim, bias=False)
        self.stem_norm = nn.LayerNorm(dim, eps=1e-6)

        # Left branch (Fig. 4): WideResNet-inspired two 3x3 depthwise convolutions
        self.branch_a = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(half, half, kernel_size=3, padding=1, groups=half, bias=False),
            nn.BatchNorm2d(half),
            nn.GELU(),
            nn.Conv2d(half, half, kernel_size=3, padding=1, groups=half, bias=False),
        )

        # Right branch (Fig. 4 & Sec. 3.4): original ConvNeXt 4x inverted bottleneck (C/2 -> 2C -> C/2)
        self.branch_b = nn.Sequential(
            nn.Conv2d(half, mlp_ratio * half, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(mlp_ratio * half, half, kernel_size=1, bias=False),
        )

        self.merge_norm = nn.BatchNorm2d(dim)
        self.merge_act = nn.GELU()
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x

        out = self.stem_dw(x)
        out = out.permute(0, 2, 3, 1)
        out = self.stem_norm(out)
        out = out.permute(0, 3, 1, 2)

        a, b = out.chunk(2, dim=1)
        a = self.branch_a(a)
        b = self.branch_b(b)

        out = torch.cat([a, b], dim=1)
        out = self.merge_norm(out)
        out = self.merge_act(out)
        out = self.drop_path(out)
        return out + shortcut


# ---------------------------------------------------------------------------
# Stem & DownSample (ConvNeXt-Tiny, Fig. 7)
# ---------------------------------------------------------------------------

class Stem(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 96) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=4, bias=False)
        self.norm = nn.LayerNorm(out_channels, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)
        return x


class DownSample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_channels, eps=1e-6)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)
        x = self.conv(x)
        return x


# ---------------------------------------------------------------------------
# JujubeNet (Fig. 7)
# ---------------------------------------------------------------------------

class JujubeNet(nn.Module):
    """JujubeNet re-implemented from Jiang et al. (Frontiers in Plant Science, 2023)."""

    def __init__(
        self,
        num_classes: int = 6,
        in_channels: int = 3,
        depths: Optional[List[int]] = None,
        dims: Optional[List[int]] = None,
        drop_path_rate: float = 0.1,
        use_cbam: bool = True,
    ) -> None:
        super().__init__()

        if depths is None:
            depths = [3, 3, 9, 3]
        if dims is None:
            dims = [96, 192, 384, 768]

        total_blocks = sum(depths)
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, total_blocks)]

        # Stage 1: Stem -> CBAM -> MDC * 3
        self.stem = Stem(in_channels, dims[0])
        self.cbam0 = CBAM(dims[0]) if use_cbam else nn.Identity()
        block_idx = 0
        self.stage1 = nn.Sequential(*[
            MDCBlock(dims[0], drop_path_rate=dp_rates[block_idx + i])
            for i in range(depths[0])
        ])
        block_idx += depths[0]

        # Stage 2: DownSample -> CBAM -> MDC * 3
        self.down1 = DownSample(dims[0], dims[1])
        self.cbam1 = CBAM(dims[1]) if use_cbam else nn.Identity()
        self.stage2 = nn.Sequential(*[
            MDCBlock(dims[1], drop_path_rate=dp_rates[block_idx + i])
            for i in range(depths[1])
        ])
        block_idx += depths[1]

        # Stage 3: DownSample -> CBAM -> MDC * 9
        self.down2 = DownSample(dims[1], dims[2])
        self.cbam2 = CBAM(dims[2]) if use_cbam else nn.Identity()
        self.stage3 = nn.Sequential(*[
            MDCBlock(dims[2], drop_path_rate=dp_rates[block_idx + i])
            for i in range(depths[2])
        ])
        block_idx += depths[2]

        # Stage 4: DownSample -> CBAM -> MDC * 3
        self.down3 = DownSample(dims[2], dims[3])
        self.cbam3 = CBAM(dims[3]) if use_cbam else nn.Identity()
        self.stage4 = nn.Sequential(*[
            MDCBlock(dims[3], drop_path_rate=dp_rates[block_idx + i])
            for i in range(depths[3])
        ])

        # Classifier head (Fig. 7): AvgPool -> LayerNorm -> Linear
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(dims[3], eps=1e-6),
            nn.Linear(dims[3], num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.cbam0(x)
        x = self.stage1(x)

        x = self.down1(x)
        x = self.cbam1(x)
        x = self.stage2(x)

        x = self.down2(x)
        x = self.cbam2(x)
        x = self.stage3(x)

        x = self.down3(x)
        x = self.cbam3(x)
        x = self.stage4(x)

        return self.classifier(x)


# ---------------------------------------------------------------------------
# build_model
# ---------------------------------------------------------------------------

def build_model(
    name: str = "jujubenet",
    num_classes: int = 5,
    in_channels: int = 3,
    pretrained: bool = False,
    **kwargs,
) -> JujubeNet:
    if pretrained:
        print(
            f"[{name}] Re-implemented from original paper (Jiang et al., 2023; "
            "no ImageNet weights); training from scratch."
        )
    kwargs.pop("pretrained", None)
    model = JujubeNet(num_classes=num_classes, in_channels=in_channels, **kwargs)
    model.num_classes = num_classes
    return model
