"""MicroNet-M0 — Official ICCV 2021 Architecture (Li et al., 2021).

Reference:
    Yunsheng Li, Yinpeng Chen, Xiyang Dai, Dongdong Chen, Mengchen Liu, Lu Yuan,
    Zicheng Liu, Lei Zhang, Nuno Vasconcelos.
    "MicroNet: Improving Image Recognition with Extremely Low FLOPs", ICCV 2021.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

ARCH_NAME = "micronet_m0"
DEFAULT_VARIANT = "micronet_m0"
MODEL_CONFIGS = {
    "micronet_m0": {"input_size": 224, "params_M": 0.380},
}


def _make_divisible(v: float, divisor: int, min_value: int | None = None) -> int:
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class _HSigmoid(nn.Module):
    def __init__(self, inplace: bool = True, h_max: float = 1.0) -> None:
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)
        self.h_max = h_max / 6.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + 3.0) * self.h_max


class _HSwish(nn.Module):
    def __init__(self, inplace: bool = True) -> None:
        super().__init__()
        self.sigmoid = _HSigmoid(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sigmoid(x)


class DYShiftMax(nn.Module):
    def __init__(self, inp: int, oup: int, reduction: int = 4, act_max: float = 1.0,
                 act_relu: bool = True, init_a=(0.0, 0.0), init_b=(0.0, 0.0),
                 g=None, expansion: bool = False) -> None:
        super().__init__()
        self.oup = oup
        self.act_max = act_max * 2.0
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.exp = 4 if act_relu else 2
        self.init_a = init_a
        self.init_b = init_b
        squeeze = max(_make_divisible(inp // reduction, 4), 4)
        self.fc = nn.Sequential(
            nn.Linear(inp, squeeze),
            nn.ReLU(inplace=True),
            nn.Linear(squeeze, oup * self.exp),
            _HSigmoid(),
        )
        self.g = 1 if g is None else g[1]
        if self.g != 1 and expansion:
            self.g = inp // self.g
        self.gc = inp // self.g
        index = torch.arange(inp, dtype=torch.long).view(1, self.g, self.gc, 1, 1)
        indexgs = torch.split(index, [1, self.g - 1], dim=1) if self.g > 1 else (index,)
        index = torch.cat((indexgs[1], indexgs[0]), dim=1) if self.g > 1 else index
        indexs = torch.split(index, [1, self.gc - 1], dim=2) if self.gc > 1 else (index,)
        index = torch.cat((indexs[1], indexs[0]), dim=2) if self.gc > 1 else index
        self.register_buffer("index", index.reshape(inp))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, self.oup * self.exp, 1, 1)
        y = (y - 0.5) * self.act_max
        x2 = x[:, self.index, :, :]
        if self.exp == 4:
            a1, b1, a2, b2 = torch.split(y, self.oup, dim=1)
            z1 = x * (a1 + self.init_a[0]) + x2 * (b1 + self.init_b[0])
            z2 = x * (a2 + self.init_a[1]) + x2 * (b2 + self.init_b[1])
            return torch.max(z1, z2)
        a1, b1 = torch.split(y, self.oup, dim=1)
        return x * (a1 + self.init_a[0]) + x2 * (b1 + self.init_b[0])


class _MaxGroupPooling(nn.Module):
    def __init__(self, channel_per_group: int = 2) -> None:
        super().__init__()
        self.channel_per_group = channel_per_group

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.channel_per_group == 1:
            return x
        b, c, h, w = x.size()
        y = x.view(b, c // self.channel_per_group, -1, h, w)
        return torch.max(y, dim=2)[0]


class _SwishLinear(nn.Module):
    def __init__(self, inp: int, oup: int) -> None:
        super().__init__()
        self.linear = nn.Sequential(
            nn.Linear(inp, oup),
            nn.BatchNorm1d(oup),
            _HSwish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _ChannelShuffle(nn.Module):
    def __init__(self, groups: int) -> None:
        super().__init__()
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        x = x.view(b, self.groups, c // self.groups, h, w)
        return torch.transpose(x, 1, 2).contiguous().view(b, -1, h, w)


class _SpatialSepConvSF(nn.Module):
    def __init__(self, inp: int, oups, kernel_size: int, stride: int) -> None:
        super().__init__()
        oup1, oup2 = oups
        self.conv = nn.Sequential(
            nn.Conv2d(inp, oup1, (kernel_size, 1), (stride, 1), (kernel_size // 2, 0), bias=False, groups=1),
            nn.BatchNorm2d(oup1),
            nn.Conv2d(oup1, oup1 * oup2, (1, kernel_size), (1, stride), (0, kernel_size // 2), bias=False, groups=oup1),
            nn.BatchNorm2d(oup1 * oup2),
            _ChannelShuffle(oup1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _StemLayer(nn.Module):
    def __init__(self, inp: int, oup: int, stride: int, groups) -> None:
        super().__init__()
        g1, g2 = groups
        self.stem = nn.Sequential(
            _SpatialSepConvSF(inp, groups, 3, stride),
            _MaxGroupPooling(2) if g1 * g2 == 2 * oup else nn.ReLU6(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class _GroupConv(nn.Module):
    def __init__(self, inp: int, oup: int, groups) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(inp, oup, 1, 1, 0, bias=False, groups=groups[0]),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _DepthSpatialSepConv(nn.Module):
    def __init__(self, inp: int, expand, kernel_size: int, stride: int) -> None:
        super().__init__()
        exp1, exp2 = expand
        hidden_dim = inp * exp1
        oup = hidden_dim * exp2
        self.conv = nn.Sequential(
            nn.Conv2d(inp, hidden_dim, (kernel_size, 1), (stride, 1), (kernel_size // 2, 0), bias=False, groups=inp),
            nn.BatchNorm2d(hidden_dim),
            nn.Conv2d(hidden_dim, oup, (1, kernel_size), (1, stride), (0, kernel_size // 2), bias=False, groups=hidden_dim),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DYMicroBlock(nn.Module):
    def __init__(self, inp: int, oup: int, kernel_size: int, stride: int, ch_exp,
                 ch_per_group, groups_1x1, act_max, init_a, init_b, init_ab3, reduction: int, dy) -> None:
        super().__init__()
        self.identity = (stride == 1 and inp == oup)
        y1, y2, y3 = dy
        t1 = ch_exp
        gs1 = ch_per_group
        _, g1, g2 = groups_1x1
        hidden_dim2 = inp * t1[0] * t1[1]

        if gs1[0] == 0:
            layers = [
                _DepthSpatialSepConv(inp, t1, kernel_size, stride),
                DYShiftMax(hidden_dim2, hidden_dim2, reduction, act_max, y2 == 2, init_a, init_b, gs1, False)
                if y2 > 0 else nn.ReLU6(inplace=True),
                _ChannelShuffle(gs1[1]),
                _ChannelShuffle(hidden_dim2 // 2) if y2 != 0 else nn.Identity(),
                _GroupConv(hidden_dim2, oup, (g1, g2)),
                DYShiftMax(oup, oup, reduction // 2, act_max, False, [init_ab3[0], 0.0], [init_ab3[1], 0.0], (g1, g2), False)
                if y3 > 0 else nn.Identity(),
                _ChannelShuffle(g2),
                _ChannelShuffle(oup // 2) if oup % 2 == 0 and y3 != 0 else nn.Identity(),
            ]
        elif g2 == 0:
            layers = [
                _GroupConv(inp, hidden_dim2, gs1),
                DYShiftMax(hidden_dim2, hidden_dim2, reduction, act_max, False, [init_ab3[0], 0.0], [init_ab3[1], 0.0], gs1, False)
                if y3 > 0 else nn.Identity(),
            ]
        else:
            layers = [
                _GroupConv(inp, hidden_dim2, gs1),
                DYShiftMax(hidden_dim2, hidden_dim2, reduction, act_max, y1 == 2, init_a, init_b, gs1, False)
                if y1 > 0 else nn.ReLU6(inplace=True),
                _ChannelShuffle(gs1[1]),
                _DepthSpatialSepConv(hidden_dim2, (1, 1), kernel_size, stride),
                DYShiftMax(hidden_dim2, hidden_dim2, reduction, act_max, y2 == 2, init_a, init_b, gs1, True)
                if y2 > 0 else nn.ReLU6(inplace=True),
                _ChannelShuffle(hidden_dim2 // 4) if y1 != 0 and y2 != 0
                else (nn.Identity() if y1 == 0 and y2 == 0 else _ChannelShuffle(hidden_dim2 // 2)),
                _GroupConv(hidden_dim2, oup, (g1, g2)),
                DYShiftMax(oup, oup, reduction // 2 if oup < hidden_dim2 else reduction, act_max, False,
                           [init_ab3[0], 0.0], [init_ab3[1], 0.0], (g1, g2), False)
                if y3 > 0 else nn.Identity(),
                _ChannelShuffle(g2),
                _ChannelShuffle(oup // 2) if y3 != 0 else nn.Identity(),
            ]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.layers(x)
        return out + x if self.identity else out


_MICRONET_M0_CFG = [
    [2, 1, 8, 3, 2, 2, 0, 4, 8, 2, 2, 2, 0, 1, 1],
    [2, 1, 12, 3, 2, 2, 0, 8, 12, 4, 4, 2, 2, 1, 1],
    [2, 1, 16, 5, 2, 2, 0, 12, 16, 4, 4, 2, 2, 1, 1],
    [1, 1, 32, 5, 1, 4, 4, 4, 32, 4, 4, 2, 2, 1, 1],
    [2, 1, 64, 5, 1, 4, 8, 8, 64, 8, 8, 2, 2, 1, 1],
    [1, 1, 96, 3, 1, 4, 8, 8, 96, 8, 8, 2, 2, 1, 2],
    [1, 1, 384, 3, 1, 4, 12, 12, 0, 0, 0, 2, 2, 1, 2],
]


class MicroNetM0(nn.Module):
    def __init__(self, num_classes: int = 5, in_channels: int = 3) -> None:
        super().__init__()
        act_max = 2.0
        init_a = (1.0, 1.0)
        init_b = (0.0, 0.0)
        init_ab3 = (1.0, 0.0)
        reduction_base = 8
        input_channel = 4
        layers = [_StemLayer(in_channels, input_channel, stride=2, groups=(2, 2))]

        for s, n, c, ks, c1, c2, g1, g2, c3, g3, g4, y1, y2, y3, r in _MICRONET_M0_CFG:
            layers.append(DYMicroBlock(
                input_channel, c, ks, s, (c1, c2), (g1, g2), (c3, g3, g4),
                act_max, init_a, init_b, init_ab3, reduction_base * r, (y1, y2, y3),
            ))
            input_channel = c
            for _ in range(1, n):
                layers.append(DYMicroBlock(
                    input_channel, c, ks, 1, (c1, c2), (g1, g2), (c3, g3, g4),
                    act_max, init_a, init_b, init_ab3, reduction_base * r, (y1, y2, y3),
                ))

        self.features = nn.Sequential(*layers)
        self.avgpool = nn.Sequential(nn.ReLU6(inplace=True), nn.AdaptiveAvgPool2d(1), _HSwish())
        self.classifier = nn.Sequential(
            _SwishLinear(input_channel, 640),
            nn.Dropout(0.05),
            nn.Linear(640, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x).flatten(1)
        return self.classifier(x)


def build_model(name: str = "micronet_m0", num_classes: int = 5, in_channels: int = 3,
                pretrained: bool = False, **kwargs) -> MicroNetM0:
    if pretrained:
        print(f"[{name}] No ImageNet-1K pretrained weights bundled; training from scratch.")
    model = MicroNetM0(num_classes=num_classes, in_channels=in_channels)
    model.num_classes = num_classes
    return model
