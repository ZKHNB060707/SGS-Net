"""Custom drop-in modules for YOLO11n improve experiments.
Sources: Project_Rice/网页 (SPD-Conv, Ghost, SimAM, HWD, PConv).
Banned elsewhere: DySample, ADown, C3k2_FasterBlock, GSConv.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ultralytics.nn.modules.block import Bottleneck, C2f, C2PSA, C3Ghost, C3k, GhostBottleneck
from ultralytics.nn.modules.conv import Conv, GhostConv, autopad


# ---------------------------------------------------------------------------
# SimAM (param-free)
# ---------------------------------------------------------------------------
class SimAM(nn.Module):
    def __init__(self, channels=None, out_channels=None, e_lambda: float = 1e-4):
        super().__init__()
        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        n = w * h - 1
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        return x * self.activaton(y)


class C2PSA_SimAM(C2PSA):
    """C2PSA with trailing SimAM (1:1 drop-in for C2PSA)."""

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        super().__init__(c1, c2, n, e)
        self.simam = SimAM()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.simam(super().forward(x))


# ---------------------------------------------------------------------------
# SPD-Conv (space-to-depth downsample)
# ---------------------------------------------------------------------------
class SPDConv(nn.Module):
    """Space-to-depth then 1x1 Conv — drop-in for stride-2 Conv."""

    default_act = nn.SiLU()

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, p=None, g: int = 1, d: int = 1, act=True):
        super().__init__()
        c1 = c1 * 4
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat(
            [x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]],
            1,
        )
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat(
            [x[..., ::2, ::2], x[..., 1::2, ::2], x[..., ::2, 1::2], x[..., 1::2, 1::2]],
            1,
        )
        return self.act(self.conv(x))


# ---------------------------------------------------------------------------
# HWD (Haar wavelet downsample)
# ---------------------------------------------------------------------------
class HWD(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        from pytorch_wavelets import DWTForward

        self.wt = DWTForward(J=1, mode="zero", wave="haar")
        self.conv = Conv(in_ch * 4, out_ch, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        yL, yH = self.wt(x)
        y_HL = yH[0][:, :, 0, ::]
        y_LH = yH[0][:, :, 1, ::]
        y_HH = yH[0][:, :, 2, ::]
        x = torch.cat([yL, y_HL, y_LH, y_HH], dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# C3k2_Ghost — GhostBottleneck / C3Ghost inside C3k2
# ---------------------------------------------------------------------------
class C3k2_Ghost(C2f):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3Ghost(self.c, self.c, 2, shortcut, g) if c3k else GhostBottleneck(self.c, self.c) for _ in range(n)
        )


# ---------------------------------------------------------------------------
# Partial Conv bottleneck → C3k2_PConv (true replace, not append)
# ---------------------------------------------------------------------------
class Partial_conv3(nn.Module):
    def __init__(self, dim: int, n_div: int = 4, forward: str = "split_cat"):
        super().__init__()
        self.dim_conv3 = max(dim // n_div, 1)
        self.dim_untouched = dim - self.dim_conv3
        self.partial_conv3 = nn.Conv2d(self.dim_conv3, self.dim_conv3, 3, 1, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        x1 = self.partial_conv3(x1)
        return torch.cat((x1, x2), 1)


class Bottleneck_PConv(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Partial_conv3(c_, 4)
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv3(self.cv2(self.cv1(x)))
        return x + y if self.add else y


class C3k2_PConv(C2f):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck_PConv(self.c, self.c, shortcut, g, e=1.0)
            for _ in range(n)
        )


# ---------------------------------------------------------------------------
# C3k2_SimAM — SimAM after standard C3k2 path
# ---------------------------------------------------------------------------
class C3k2_SimAM(C2f):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )
        self.simam = SimAM()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.simam(self.cv2(torch.cat(y, 1)))


__all__ = [
    "SimAM",
    "C2PSA_SimAM",
    "SPDConv",
    "HWD",
    "C3k2_Ghost",
    "C3k2_PConv",
    "C3k2_SimAM",
    "Partial_conv3",
    "Bottleneck_PConv",
    "GhostConv",
]
