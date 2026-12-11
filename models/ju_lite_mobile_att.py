"""Ju-LiteMobileAtt — Re-implemented from original paper (Zhu et al., 2025).

Reference:
    Xiyuan Zhu, Hongtao Dang, Xiaoyuan Jin, Xun Li.
    "Ju-LiteMobileAtt: A lightweight attention network for efficient jujube defect
    classification", PLOS ONE 20(12): e0337898, 2025.
    DOI: 10.1371/journal.pone.0337898

Implementation notes (re-implemented from original paper; no official code released):
    - Backbone: 7-stage MobileNetV2 inverted-residual hierarchy with ReLU6 (Fig. 1, Table 1),
      preceded by a 3x3 stride-2 ConvBNHSwish stem (3 -> 32) and followed by CascadedRCAM
      and a 1x1 ConvBNHSwish head (160 -> 1280) + GAP + Flatten + Linear (Fig. 4).
    - CoordAtt (Section 3.3, Fig. 2, Eq. 1): cascaded SE (r=16, 1x1 Conv) + directional
      ECA (3x3 depthwise GroupConv, zero-initialized per Sec. 3.4 -> channel mean -> Sigmoid)
      + residual connection, selectively embedded at the final block of Stages 1--6 (Table 1,
      Section 5.1 scheme (a)).
    - EfficientRCAM (Section 3.4, Section 5.2, Fig. 3): closed-loop bottleneck:
      3x3 DWConv-BN-HSwish -> 1x1 Conv (C -> C/4)-BN-HSwish -> CoordAtt(C/4) ->
      1x1 Pw expand (C/4 -> C)-BN -> (+ Input) -> HSwish.
    - CascadedRCAM (Section 3.5, Fig. 4, Eq. 3): EfficientRCAM + residual fusion with
      input + 2x channel compression (320 -> 160) via 1x1 ConvBNHSwish.
    - Complexity alignment (224x224, 6 classes):
        * Paper Table 5: 2.16 M params, 0.32 G FLOPs (GMACs; ResNet18=1.82 G, EffNet-B0=0.41 G).
        * This re-implementation: 2.162 M params (+0.09%), 0.3155 GMACs (ptflops -> 0.32 G) /
          0.3231 GMACs (thop -> 0.32 G) — exact match to published Table 5 rounding.
"""

from __future__ import annotations

import torch
import torch.nn as nn


ARCH_NAME = "ju_lite_mobile_att"
ARCH_ALIASES = ["julitemobileatt", "Ju-LiteMobileAtt"]
DEFAULT_VARIANT = "ju_lite_mobile_att"
MODEL_CONFIGS = {
    "ju_lite_mobile_att": {
        "input_size": 224,
        "params_M": 2.162,
        "note": "Re-implemented from original paper (Zhu et al., PLOS ONE 2025, DOI: 10.1371/journal.pone.0337898)",
    },
}


class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        inp: int,
        oup: int,
        k: int = 3,
        stride: int = 1,
        groups: int = 1,
        act: str = "hswish",
    ) -> None:
        act_layer = nn.Hardswish(inplace=True) if act == "hswish" else nn.ReLU6(inplace=True)
        super().__init__(
            nn.Conv2d(inp, oup, k, stride, k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(oup),
            act_layer,
        )


class CoordAttComposite(nn.Module):
    """Fig. 2 & Eq. (1) in Zhu et al. (2025): SE channel screening + directional ECA + residual."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        # Zero-initialized directional group conv (Section 3.4)
        self.dir_conv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )
        nn.init.zeros_(self.dir_conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x * self.se(x)
        spatial_gate = torch.sigmoid(self.dir_conv(xs).mean(dim=1, keepdim=True))
        return (xs * spatial_gate) + x


class EfficientRCAM(nn.Module):
    """Fig. 3, Sec. 3.4 & Sec. 5.2 in Zhu et al. (2025): closed-loop DW + compress + CoordAtt + expand."""

    def __init__(self, channels: int, compress_ratio: int = 4, se_reduction: int = 16) -> None:
        super().__init__()
        mid = max(channels // compress_ratio, 8)
        self.dw = ConvBNAct(channels, channels, k=3, stride=1, groups=channels, act="hswish")
        self.compress = ConvBNAct(channels, mid, k=1, stride=1, act="hswish")
        self.att = CoordAttComposite(mid, reduction=se_reduction)
        self.pw_expand = nn.Sequential(
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.out_act = nn.Hardswish(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dw(x)
        out = self.compress(out)
        out = self.att(out)
        out = self.pw_expand(out)
        return self.out_act(x + out)


class CascadedRCAM(nn.Module):
    """Fig. 4 & Eq. (3) in Zhu et al. (2025): EfficientRCAM + residual fusion + 2x channel compression."""

    def __init__(self, channels: int, compress_ratio: int = 4, se_reduction: int = 16) -> None:
        super().__init__()
        self.rcam = EfficientRCAM(channels, compress_ratio=compress_ratio, se_reduction=se_reduction)
        self.adapt = ConvBNAct(channels, channels // 2, k=1, stride=1, act="hswish")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapt(x + self.rcam(x))


class InvertedResidualAtt(nn.Module):
    """MobileNetV2 inverted residual block (Fig. 1) with optional trailing CoordAtt (Table 1)."""

    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int,
        expand_ratio: int,
        use_att: bool = False,
    ) -> None:
        super().__init__()
        hidden = int(round(inp * expand_ratio))
        self.use_res = (stride == 1 and inp == oup)
        layers = []
        if expand_ratio != 1:
            layers.append(ConvBNAct(inp, hidden, k=1, stride=1, act="relu6"))
        layers.extend([
            ConvBNAct(hidden, hidden, k=3, stride=stride, groups=hidden, act="relu6"),
            nn.Conv2d(hidden, oup, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)
        self.att = CoordAttComposite(oup) if use_att else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.att(self.conv(x))
        return x + out if self.use_res else out


class JuLiteMobileAtt(nn.Module):
    """Ju-LiteMobileAtt re-implemented from Zhu et al. (PLOS ONE, 2025)."""

    def __init__(self, num_classes: int = 6, in_channels: int = 3) -> None:
        super().__init__()
        self.stem = ConvBNAct(in_channels, 32, k=3, stride=2, act="hswish")
        # Table 1 of Zhu et al. (2025): (expand_ratio, out_channels, blocks, stride, att_on_last)
        stage_cfg = [
            (1, 16, 1, 1, False),   # Stage 0
            (6, 24, 2, 2, True),    # Stage 1 (CoordAtt at 2nd block)
            (6, 32, 3, 2, True),    # Stage 2 (CoordAtt at 3rd block)
            (6, 64, 4, 2, True),    # Stage 3 (CoordAtt at 4th block)
            (6, 96, 3, 1, True),    # Stage 4 (CoordAtt at 3rd block)
            (6, 160, 3, 2, True),   # Stage 5 (CoordAtt at 3rd block)
            (6, 320, 1, 1, True),   # Stage 6 (CoordAtt at 1st block)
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
        self.cascaded_rcam = CascadedRCAM(320)  # 320 -> 160 (2x compression, Eq. 3)
        self.head = ConvBNAct(160, 1280, k=1, stride=1, act="hswish")
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.2)
        self.classifier = nn.Linear(1280, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m.weight.abs().sum() == 0:
                    continue  # Preserve zero-initialized CoordAtt directional conv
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


def build_model(
    name: str = "ju_lite_mobile_att",
    num_classes: int = 5,
    in_channels: int = 3,
    pretrained: bool = False,
    **kwargs,
) -> JuLiteMobileAtt:
    if pretrained:
        print(
            f"[{name}] Re-implemented from original paper (Zhu et al., 2025; "
            "no ImageNet weights); training from scratch."
        )
    kwargs.pop("pretrained", None)
    model = JuLiteMobileAtt(num_classes=num_classes, in_channels=in_channels)
    model.num_classes = num_classes
    return model
