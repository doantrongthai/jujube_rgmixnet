"""Ju-LiteMobileAtt — Published PLOS ONE 2025 Jujube Defect Classifier (Zhu et al., 2025).

Reference:
    Xiyuan Zhu, Hongtao Dang, Xiaoyuan Jin, Xun Li.
    "Ju-LiteMobileAtt: A lightweight attention network for efficient jujube defect
    classification", PLOS ONE 20(12): e0337898, 2025.
    DOI: 10.1371/journal.pone.0337898

Faithful 224x224 implementation matching Table 1 (7 MobileNetV2 inverted-residual stages
with CoordAtt applied at the final block of Stages 1--6) and Sections 3.3--3.6
(CoordAtt SE+ECA composite, EfficientRCAM, CascadedRCAM with 2x channel compression).
"""

from __future__ import annotations

import torch
import torch.nn as nn

ARCH_NAME = "ju_lite_mobile_att"
ARCH_ALIASES = ["julitemobileatt"]
DEFAULT_VARIANT = "ju_lite_mobile_att"
MODEL_CONFIGS = {
    "ju_lite_mobile_att": {"input_size": 224, "params_M": 2.123},
}


class ConvBNHSwish(nn.Sequential):
    def __init__(self, inp: int, oup: int, k: int = 3, stride: int = 1, groups: int = 1) -> None:
        super().__init__(
            nn.Conv2d(inp, oup, k, stride, k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(oup),
            nn.Hardswish(inplace=True),
        )


class CoordAttComposite(nn.Module):
    """Eq. (1) in Zhu et al. (2025): SE channel screening + depthwise spatial ECA + residual."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=True),
            nn.Sigmoid(),
        )
        self.dir_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        nn.init.zeros_(self.dir_conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.se(x)
        xs = x * s
        spatial_gate = torch.sigmoid(self.dir_conv(xs).mean(dim=1, keepdim=True))
        return (xs * spatial_gate) + x


class EfficientRCAM(nn.Module):
    """Section 3.4 / Eq. (4) in Zhu et al. (2025): 3x3 DW ConvBNHSwish + CoordAtt."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw = ConvBNHSwish(channels, channels, k=3, stride=1, groups=channels)
        self.att = CoordAttComposite(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.att(self.dw(x))


class CascadedRCAM(nn.Module):
    """Section 3.5 / Eq. (3) in Zhu et al. (2025): EfficientRCAM + residual fusion + 2x channel compression."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.rcam = EfficientRCAM(channels)
        self.adapt = ConvBNHSwish(channels, channels // 2, k=1, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapt(x + self.rcam(x))


class InvertedResidualAtt(nn.Module):
    def __init__(self, inp: int, oup: int, stride: int, expand_ratio: int, use_att: bool = False) -> None:
        super().__init__()
        hidden = int(round(inp * expand_ratio))
        self.use_res = (stride == 1 and inp == oup)
        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNHSwish(inp, hidden, k=1, stride=1))
        layers.extend([
            ConvBNHSwish(hidden, hidden, k=3, stride=stride, groups=hidden),
            nn.Conv2d(hidden, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)
        self.att = CoordAttComposite(oup) if use_att else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.att(self.conv(x))
        return x + out if self.use_res else out


class JuLiteMobileAtt(nn.Module):
    """7-stage MobileNetV2 + selective CoordAtt + CascadedRCAM (Zhu et al., PLOS ONE 2025)."""

    def __init__(self, num_classes: int = 6, in_channels: int = 3) -> None:
        super().__init__()
        self.stem = ConvBNHSwish(in_channels, 32, k=3, stride=2)
        # Table 1 of Zhu et al. (2025): (expand_ratio, out_channels, blocks, stride, att_on_last)
        stage_cfg = [
            (1, 16, 1, 1, False),   # Stage 0
            (6, 24, 2, 2, True),    # Stage 1 (att at 2nd block)
            (6, 32, 3, 2, True),    # Stage 2 (att at 3rd block)
            (6, 64, 4, 2, True),    # Stage 3 (att at 4th block)
            (6, 96, 3, 1, True),    # Stage 4 (att at 3rd block)
            (6, 160, 3, 2, True),   # Stage 5 (att at 3rd block)
            (6, 320, 1, 1, True),   # Stage 6 (att at 1st block)
        ]
        blocks = []
        in_c = 32
        for t, out_c, n, s, att_last in stage_cfg:
            for i in range(n):
                stride = s if i == 0 else 1
                use_att = att_last and (i == n - 1)
                blocks.append(InvertedResidualAtt(in_c, out_c, stride, t, use_att=use_att))
                in_c = out_c
        self.features = nn.Sequential(*blocks)
        self.cascaded_rcam = CascadedRCAM(320)  # 320 -> 160 (2x compression)
        self.head = ConvBNHSwish(160, 1280, k=1, stride=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.2)
        self.classifier = nn.Linear(1280, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m.weight.abs().sum() == 0:
                    continue
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.cascaded_rcam(x)
        x = self.head(x)
        x = self.pool(x).flatten(1)
        return self.classifier(self.drop(x))


def build_model(name: str = "ju_lite_mobile_att", num_classes: int = 5, in_channels: int = 3,
                pretrained: bool = False, **kwargs) -> JuLiteMobileAtt:
    if pretrained:
        print(f"[{name}] Domain-specific jujube architecture (no ImageNet weights); training from scratch.")
    model = JuLiteMobileAtt(num_classes=num_classes, in_channels=in_channels)
    model.num_classes = num_classes
    return model
