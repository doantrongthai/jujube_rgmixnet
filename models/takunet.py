"""TakuNet — Official PyTorch implementation (Rossi et al., IEEE/CVF WACVW 2025).

Reference:
    Daniel Rossi, Guido Borghi, Roberto Vezzani.
    "TakuNet: an Energy-Efficient CNN for Real-Time Inference on Embedded UAV Systems
    in Emergency Response Scenarios", IEEE/CVF WACVW 2025.
    Official source: https://github.com/DanielRossi1/TakuNet
"""

from __future__ import annotations

import torch
import torch.nn as nn

ARCH_NAME = "takunet"
DEFAULT_VARIANT = "takunet"
MODEL_CONFIGS = {
    "takunet": {"input_size": 224, "params_M": 0.038},
}


class GRN(nn.Module):
    """Global Response Normalization (ConvNeXt V2 / TakuNet)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class TakuStem(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, reduction: int = 4) -> None:
        super().__init__()
        stride1 = 2 if reduction % 2 == 0 else 1
        stride2 = 2 if reduction % 4 == 0 else 1
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride1, padding=2, dilation=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride2, padding=2, groups=out_channels),
            nn.BatchNorm2d(out_channels),
            nn.ReLU6(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class TakuBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1, dilation: int = 1) -> None:
        super().__init__()
        self.skip_conn = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.dwconv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation,
            groups=out_channels if in_channels == out_channels else 1,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU6()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = self.skip_conn(x)
        x = self.bn(self.dwconv(x))
        return self.activation(x) + skip


class TakuDownSampler(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 pooling: type = nn.MaxPool2d, dense: bool = True) -> None:
        super().__init__()
        self.dense = dense
        dense_channels = in_channels + hidden_channels
        ds_channels = out_channels if dense else hidden_channels

        if dense:
            self.dense_fc = nn.Conv2d(dense_channels, out_channels, kernel_size=1, stride=1, groups=dense_channels // 4)
            self.batch_norm = nn.BatchNorm2d(out_channels)
            self.activation = nn.ReLU6()
        else:
            self.dense_fc = None
            self.batch_norm = None
            self.activation = None

        self.downsampler = nn.Sequential(
            nn.Conv2d(ds_channels, out_channels, kernel_size=1, stride=1, bias=False) if not dense else nn.Identity(),
            pooling(kernel_size=2, stride=2),
        )
        self.grn = GRN(out_channels)

    def forward(self, x: torch.Tensor, dense_x: torch.Tensor) -> torch.Tensor:
        if self.dense and dense_x is not None:
            b, _, h, w = x.size()
            x = torch.cat([x.view(b, -1, 1, h, w), dense_x.view(b, -1, 1, h, w)], dim=2)
            x = x.reshape(b, -1, h, w)
            x = self.activation(self.batch_norm(self.dense_fc(x)))
        return self.grn(self.downsampler(x))


class TakuStage(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 depth: int, pooling: type, dense: bool = True) -> None:
        super().__init__()
        layers = []
        for i in range(depth):
            c_in = in_channels if i == 0 else hidden_channels
            layers.append(TakuBlock(c_in, hidden_channels, kernel_size=3, stride=1, padding=1, dilation=1))
        self.stage = nn.Sequential(*layers)
        self.downsampler = TakuDownSampler(in_channels, hidden_channels, out_channels, pooling=pooling, dense=dense)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stage(x)
        return self.downsampler(out, dense_x=x)


class TakuNet(nn.Module):
    def __init__(self, num_classes: int = 5, in_channels: int = 3,
                 depths=(5, 5, 5, 4), widths=(40, 80, 160, 240),
                 stem_reduction: int = 4, dense: bool = True) -> None:
        super().__init__()
        poolings = [nn.MaxPool2d, nn.MaxPool2d, nn.MaxPool2d, nn.AvgPool2d]
        stages = [TakuStem(in_channels, widths[0], reduction=stem_reduction)]
        for i in range(len(depths)):
            depth = depths[i] if i < len(depths) - 1 else depths[i] - 1
            hidden_c = widths[i]
            out_c = widths[i + 1] if i < len(depths) - 1 else widths[i]
            stages.append(TakuStage(widths[i], hidden_c, out_c, depth, poolings[i], dense=dense))
        self.backbone = nn.Sequential(*stages)
        last_c = widths[-1]
        self.refiner = nn.Sequential(
            nn.Conv2d(last_c, last_c, kernel_size=3, stride=1, padding=1, groups=last_c),
            nn.BatchNorm2d(last_c),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(last_c, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.refiner(x)
        return self.classifier(x)


def build_model(name: str = "takunet", num_classes: int = 5, in_channels: int = 3,
                pretrained: bool = False, **kwargs) -> TakuNet:
    if pretrained:
        print(f"[{name}] No ImageNet-1K pretrained weights available; training from scratch.")
    model = TakuNet(num_classes=num_classes, in_channels=in_channels)
    model.num_classes = num_classes
    return model
