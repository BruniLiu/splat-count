"""二维高斯基元输出头与可微渲染：对 GDSNet（Shang 等，NeurIPS 2026）思路的简化实现。

每个 1/8 输出单元预测一个高斯基元：人数权重 rho >= 0、中心偏移、尺度。
密度图由各基元直接相加得到（不是 3DGS 的 alpha 混合）：D(x) = sum_i rho_i G_i(x)。
每个 G_i 在渲染网格上离散归一化为 1，因此 sum_x D(x) = sum_i rho_i，基元重叠也不会重复计数。
与 GDSNet 的差别：锚点是规则网格而不是 Delaunay 控制点；协方差为轴对齐（不旋转），
于是二维高斯可分离，D = Gy^T diag(rho) Gx，用一次矩阵乘法渲染整幅图，无需截断窗口。

三种头（论文中的 C0、C、D）：
  iso + free  无约束：中心偏移为线性输出，sigma = softplus，只保证为正
  iso         中心偏移限制在 +-R_MAX 像素（tanh），sigma 限制在 [S_MIN, S_MAX]（sigmoid）
  aniso       同上，sigma_x、sigma_y 的几何平均在 [S_MIN, S_MAX] 内，长宽比不超过 GAMMA
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from csrnet import CSRNet
from dataset import STRIDE

R_MAX, S_MIN, S_MAX, GAMMA = 8.0, 1.0, 24.0, 3.0
CHANNELS = {"density": 1, "iso": 4, "aniso": 5}


def axis_weights(mu, sigma, n, stride):
    """一维离散归一化高斯。mu、sigma 形如 (B, K)，网格点为各像素块中心；返回 (B, K, n)，沿最后一维和为 1。
    用 softmax 归一化，sigma 远小于网格间距时也不会下溢成 0/0。"""
    grid = torch.arange(n, device=mu.device, dtype=mu.dtype) * stride + stride / 2
    return torch.softmax(-(grid - mu[..., None]) ** 2 / (2 * sigma[..., None] ** 2), dim=-1)


def render(rho, mu, sigma, out_hw, stride):
    """rho (B,K)；mu、sigma (B,K,2)，按 (x, y) 排列、单位为输入像素。返回 (B,1,h,w) 密度图，总和等于 rho 之和。"""
    h, w = out_hw
    gx = axis_weights(mu[..., 0], sigma[..., 0], w, stride)
    gy = axis_weights(mu[..., 1], sigma[..., 1], h, stride)
    return torch.bmm((gy * rho[..., None]).transpose(1, 2), gx)[:, None]


class CountNet(CSRNet):
    """CSRNet 骨干 + 可替换的输出头，参数名与 CSRNet 相同，旧权重可直接载入。

    forward 返回放大 SCALE 倍的密度图（与 CSRNet 的约定一致，求和除以 SCALE 即人数）；
    高斯头默认在 1/8 网格上渲染，stride=4 等可渲染更细的网格，人数不变。"""

    def __init__(self, head="density", free=False, nonneg=False, pretrained=True):
        super().__init__(pretrained)
        assert head in CHANNELS and not (free and head != "iso")
        self.head, self.free, self.nonneg = head, free, nonneg
        if head != "density":
            self.output = nn.Conv2d(64, CHANNELS[head], 1)
            nn.init.normal_(self.output.weight, std=0.01)
            nn.init.zeros_(self.output.bias)

    def primitives(self, y):
        """y (B,C,h8,w8) -> rho (B,K)、mu (B,K,2)、sigma (B,K,2)，K = h8*w8。"""
        b, _, h8, w8 = y.shape
        t = y.flatten(2).to(torch.promote_types(y.dtype, torch.float32))  # 混合精度下也用 fp32
        ii, jj = torch.meshgrid(torch.arange(h8, device=y.device), torch.arange(w8, device=y.device),
                                indexing="ij")
        anchor = torch.stack([jj.flatten(), ii.flatten()], -1).to(t.dtype) * STRIDE + STRIDE / 2  # (K,2)
        rho = t[:, 0].abs()  # 与 Bayesian Loss 原实现相同，用绝对值保证非负
        if self.free:
            mu = anchor + STRIDE * t[:, 1:3].transpose(1, 2)
            s = 18 * F.softplus(t[:, 3]) + 0.1  # 初值约 12.5 像素，与有约束的头相同
            sigma = torch.stack([s, s], -1)
        else:
            mu = anchor + R_MAX * torch.tanh(t[:, 1:3]).transpose(1, 2)
            g = S_MIN + (S_MAX - S_MIN) * torch.sigmoid(t[:, 3])
            r = math.log(GAMMA) * torch.tanh(t[:, 4]) if self.head == "aniso" else torch.zeros_like(g)
            sigma = torch.stack([g * torch.exp(r / 2), g * torch.exp(-r / 2)], -1)
        return rho, mu, sigma

    def forward(self, x, stride=STRIDE):
        y = self.output(self.backend(self.frontend(x)))
        if self.head == "density":
            return y.abs() if self.nonneg else y
        h8, w8 = y.shape[-2:]
        with torch.autocast(y.device.type, enabled=False):  # 渲染用 fp32，保证人数守恒
            return render(*self.primitives(y), (h8 * STRIDE // stride, w8 * STRIDE // stride), stride)
