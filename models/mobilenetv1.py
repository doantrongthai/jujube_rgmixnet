"""MobileNetV1 (0.25x and 0.50x width multipliers) — Howard et al., 2017.

Canonical sub-1M depthwise-separable CNN baselines:
    - mobilenetv1_025: width_mult=0.25 (~0.22M params)
    - mobilenetv1_050: width_mult=0.50 (~0.83M params)
"""

from __future__ import annotations

import torch
import torch.nn as nn

ARCH_NAME = "mobilenetv1"
DEFAULT_VARIANT = "mobilenetv1_050"
MODEL_CONFIGS = {
    "mobilenetv1_025": {"input_size": 224, "width_mult": 0.25, "params_M": 0.218},
    "mobilenetv1_050": {"input_size": 224, "width_mult": 0.50, "params_M": 0.832},
}


def _conv_bn(inp: int, oup: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU(inplace=True),
    )


def _conv_dw(inp: int, oup: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
        nn.BatchNorm2d(inp),
        nn.ReLU(inplace=True),
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU(inplace=True),
    )


class MobileNetV1(nn.Module):
    def __init__(self, num_classes: int = 5, in_channels: int = 3, width_mult: float = 0.50) -> None:
        super().__init__()
        c = lambda ch: max(1, int(round(ch * width_mult)))
        self.features = nn.Sequential(
            _conv_bn(in_channels, c(32), 2),
            _conv_dw(c(32), c(64), 1),
            _conv_dw(c(64), c(128), 2),
            _conv_dw(c(128), c(128), 1),
            _conv_dw(c(128), c(256), 2),
            _conv_dw(c(256), c(256), 1),
            _conv_dw(c(256), c(512), 2),
            _conv_dw(c(512), c(512), 1),
            _conv_dw(c(512), c(512), 1),
            _conv_dw(c(512), c(512), 1),
            _conv_dw(c(512), c(512), 1),
            _conv_dw(c(512), c(512), 1),
            _conv_dw(c(512), c(1024), 2),
            _conv_dw(c(1024), c(1024), 1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c(1024), num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


def build_model(name: str = "mobilenetv1_050", num_classes: int = 5, in_channels: int = 3,
                pretrained: bool = False, **kwargs) -> MobileNetV1:
    if pretrained:
        print(f"[{name}] No ImageNet-1K pretrained weights bundled; training from scratch.")
    cfg = MODEL_CONFIGS[name]
    model = MobileNetV1(num_classes=num_classes, in_channels=in_channels, width_mult=cfg["width_mult"])
    model.num_classes = num_classes
    return model
