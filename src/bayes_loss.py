"""Bayesian Loss（Ma 等，ICCV 2019）及背景项，按原文式 (3)(13)(14) 实现。

每个像素 x 对各标注点 n 的后验 P(n|x) 由高斯似然经逐像素归一化得到，另加一个“虚拟背景点”：
它位于最近标注点外侧距离 d 处，因此背景似然取决于 (d - ||x - z_nearest||)。
对每个像素，各标注点与背景的后验之和为 1，即一组单位分解（PoU）。
每个人的期望计数 E[c_n] = sum_x P(n|x) D(x)，损失为 sum_n |t_n - E[c_n]| + |E[c_0]|。
各项期望之和恰为 sum_x D(x)，总人数守恒。
"""
import torch

SIGMA = 8.0      # 似然高斯的标准差（像素），原文取 8
BG_RATIO = 0.15  # 背景距离 d = 图像短边的 15%，原文设置


@torch.no_grad()
def posterior(points, margin, out_hw, stride, sigma=SIGMA):
    """points (N,2) 为 (x, y) 像素坐标；返回 (N+1, h*w) 后验，最后一行为背景，每列和为 1。"""
    h, w = out_hw
    dev = points.device
    ys = torch.arange(h, device=dev, dtype=torch.float32) * stride + stride / 2
    xs = torch.arange(w, device=dev, dtype=torch.float32) * stride + stride / 2
    d2 = (xs[None, None, :] - points[:, 0, None, None]) ** 2 + (ys[None, :, None] - points[:, 1, None, None]) ** 2
    d2 = d2.reshape(len(points), -1)
    near = d2.min(0).values.sqrt()
    logit = torch.cat([-d2, -((margin - near) ** 2)[None]], 0) / (2 * sigma ** 2)
    return torch.softmax(logit, 0)


def bayes_loss(den, batch_points, stride):
    """den (B,1,h,w)：密度图（人数单位）；batch_points：每幅图 (points (N,2), targets (N,), margin)。"""
    loss = den.new_zeros(())
    for d, (pts, tgt, margin) in zip(den, batch_points):
        if len(pts) == 0:
            loss = loss + d.sum().abs()
            continue
        e = posterior(pts, margin, d.shape[-2:], stride) @ d.reshape(-1)
        loss = loss + (tgt - e[:-1]).abs().sum() + e[-1].abs()
    return loss / len(den)
