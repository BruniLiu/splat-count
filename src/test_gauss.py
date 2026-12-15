"""高斯基元头、渲染与 Bayesian Loss 的单元测试：python -m pytest src/test_gauss.py -q"""
import math

import numpy as np
import pytest
import torch

from bayes_loss import bayes_loss, posterior
from csrnet import CSRNet
from gauss_head import GAMMA, R_MAX, S_MAX, S_MIN, CountNet, render
from train_csrnet import crop_points, head_boxes

torch.manual_seed(0)
D = torch.float64


def random_prims(b, k, h, w, stride, far=False):
    rho = torch.rand(b, k, dtype=D) * 3
    span = torch.tensor([w * stride, h * stride], dtype=D)
    lo, hi = (-2 * span, 3 * span) if far else (torch.zeros(2, dtype=D), span)
    mu = lo + (hi - lo) * torch.rand(b, k, 2, dtype=D)
    sigma = 0.05 + 30 * torch.rand(b, k, 2, dtype=D)  # 包括远小于网格间距的尺度
    return rho, mu, sigma


@pytest.mark.parametrize("far", [False, True])
@pytest.mark.parametrize("stride", [1, 4, 8])
def test_render_conserves_count(far, stride):
    """每个基元离散归一化：渲染图总和等于 rho 之和，基元靠近边界、落在图外或尺度极小时也成立。"""
    rho, mu, sigma = random_prims(3, 50, 7, 9, stride, far)
    den = render(rho, mu, sigma, (7, 9), stride)
    assert den.shape == (3, 1, 7, 9)
    assert torch.allclose(den.sum((1, 2, 3)), rho.sum(1), rtol=1e-12)
    assert (den >= 0).all()


def test_render_matches_direct_sum():
    """可分离矩阵乘法渲染与逐基元直接求和一致。"""
    rho, mu, sigma = random_prims(2, 6, 5, 4, 8)
    den = render(rho, mu, sigma, (5, 4), 8)
    ys, xs = torch.meshgrid(torch.arange(5, dtype=D) * 8 + 4, torch.arange(4, dtype=D) * 8 + 4, indexing="ij")
    ref = torch.zeros(2, 5, 4, dtype=D)
    for b in range(2):
        for k in range(6):
            g = torch.exp(-(xs - mu[b, k, 0]) ** 2 / (2 * sigma[b, k, 0] ** 2)
                          - (ys - mu[b, k, 1]) ** 2 / (2 * sigma[b, k, 1] ** 2))
            ref[b] += rho[b, k] * g / g.sum()
    assert torch.allclose(den[:, 0], ref, rtol=1e-10, atol=1e-12)


def test_render_gradcheck():
    rho, mu, sigma = random_prims(1, 3, 4, 5, 8)
    sigma = sigma.clamp(min=2.0)  # 极小尺度时 softmax 饱和，有限差分不可靠
    args = [t.clone().requires_grad_() for t in (rho, mu, sigma)]
    assert torch.autograd.gradcheck(lambda r, m, s: render(r, m, s, (4, 5), 8), args)


def net(head, **kw):
    torch.manual_seed(1)
    return CountNet(head, pretrained=False, **kw).double().eval()


def test_density_head_matches_csrnet():
    """density 头与 CSRNet 参数名一致，载入同一权重输出相同；旧检查点可直接载入。"""
    a, b = CSRNet(pretrained=False).double().eval(), net("density")
    b.load_state_dict(a.state_dict())
    x = torch.randn(1, 3, 64, 48, dtype=D)
    assert torch.equal(a(x), b(x))


@pytest.mark.parametrize("head,free", [("iso", False), ("iso", True), ("aniso", False)])
def test_forward_count_independent_of_render_stride(head, free):
    m = net(head, free=free)
    with torch.no_grad():
        m.output.weight.normal_(std=0.5)
        m.output.bias.normal_(std=2.0)
    x = torch.randn(2, 3, 64, 48, dtype=D)
    ys = [m(x, stride=s) for s in (8, 4, 2, 1)]
    assert [tuple(y.shape[-2:]) for y in ys] == [(8, 6), (16, 12), (32, 24), (64, 48)]
    for y in ys[1:]:
        assert torch.allclose(y.sum((1, 2, 3)), ys[0].sum((1, 2, 3)), rtol=1e-10)


def test_aniso_with_unit_aspect_equals_iso():
    iso, aniso = net("iso"), net("aniso")
    aniso.load_state_dict({k: v for k, v in iso.state_dict().items() if not k.startswith("output")}, strict=False)
    with torch.no_grad():
        w, b = torch.randn(4, 64, 1, 1, dtype=D) * 0.3, torch.randn(4, dtype=D)
        iso.output.weight.copy_(w), iso.output.bias.copy_(b)
        aniso.output.weight.zero_(), aniso.output.bias.zero_()
        aniso.output.weight[:4].copy_(w), aniso.output.bias[:4].copy_(b)
    x = torch.randn(1, 3, 48, 40, dtype=D)
    assert torch.allclose(iso(x, stride=2), aniso(x, stride=2), rtol=1e-12)


@pytest.mark.parametrize("head", ["iso", "aniso"])
def test_constraints_hold_for_extreme_outputs(head):
    m = net(head)
    y = 60 * torch.randn(2, m.output.out_channels, 5, 6, dtype=D)
    rho, mu, sigma = m.primitives(y)
    jj, ii = torch.meshgrid(torch.arange(6), torch.arange(5), indexing="xy")
    anchor = torch.stack([jj.flatten(), ii.flatten()], -1).to(D) * 8 + 4
    assert (rho >= 0).all()
    assert ((mu - anchor).abs() <= R_MAX + 1e-9).all()
    g = sigma.prod(-1).sqrt()
    assert (g >= S_MIN - 1e-9).all() and (g <= S_MAX + 1e-9).all()
    ratio = sigma.max(-1).values / sigma.min(-1).values
    assert (ratio <= GAMMA + 1e-9).all()
    if head == "iso":
        assert torch.equal(sigma[..., 0], sigma[..., 1])


def test_posterior_is_partition_of_unity():
    pts = torch.tensor([[10.0, 12.0], [40.0, 33.0], [41.0, 30.0], [200.0, 5.0]])
    p = posterior(pts, 60.0, (20, 30), 8)
    assert p.shape == (5, 600)
    assert torch.allclose(p.sum(0), torch.ones(600), atol=1e-6)
    # 远离所有点处背景占优，点所在像素该点占优
    far = 19 * 30 + 29  # 右下角像素，中心 (236, 156)
    assert p[-1, far] > 0.99
    assert p[0, 1 * 30 + 1] > 0.99  # 点 (10, 12) 所在像素 (列 1, 行 1)


def test_bayes_loss_zero_for_ideal_density():
    """点彼此远离时，在每个点所在像素放 1 个人，期望计数恰为 1，背景为 0，损失近似为 0。"""
    pts = torch.tensor([[12.0, 20.0], [100.0, 60.0], [180.0, 140.0]])
    den = torch.zeros(1, 1, 24, 30)
    for x, y in pts:
        den[0, 0, int(y) // 8, int(x) // 8] = 1
    good = bayes_loss(den, [(pts, torch.ones(3), 60.0)], 8)
    assert good < 1e-4
    den[0, 0, 0, 29] = 2  # 远离所有点的 2 个人应计入背景项
    assert torch.isclose(bayes_loss(den, [(pts, torch.ones(3), 60.0)], 8), good + 2, atol=1e-3)


def test_bayes_loss_expectations_sum_to_count():
    pts = torch.rand(40, 2) * 200
    den = torch.rand(1, 1, 25, 25)
    p = posterior(pts, 30.0, (25, 25), 8)
    assert torch.isclose((p @ den.reshape(-1)).sum(), den.sum(), rtol=1e-5)


def test_bayes_loss_empty_crop():
    den = torch.full((1, 1, 4, 4), 0.25)
    assert torch.isclose(bayes_loss(den, [(torch.zeros(0, 2), torch.zeros(0), 30.0)], 8), torch.tensor(4.0))


def test_head_boxes():
    p = np.array([[0.0, 0], [3, 4], [0, 10], [100, 100], [500, 500]])
    b = head_boxes(p)
    assert b.shape == (5, 3)
    assert np.isclose(b[0, 2], (5 + 10 + 100 * math.sqrt(2)) / 3)
    assert b[:, 2].min() >= 4 and b[:, 2].max() <= 128
    assert head_boxes(p[:1])[0, 2] == 128


def test_crop_points():
    p = torch.tensor([[50.0, 50, 10], [100, 30, 10], [104, 30, 10], [20, 200, 8]])
    q, t = crop_points(p, 0, 0, 100, 1.0, False, 100)
    # 第 2 个点的框一半在裁剪区内；第 3 个只有 10% 在内被丢弃；第 4 个在裁剪区外
    assert torch.allclose(q, torch.tensor([[50.0, 50], [100, 30]]))
    assert torch.allclose(t, torch.tensor([1.0, 0.5]))
    q2, t2 = crop_points(p, 0, 0, 100, 2.0, True, 200)  # 缩放 2 倍后翻转，x -> 200 - 2x
    assert torch.allclose(q2, torch.tensor([[100.0, 100], [0, 60]]))
    assert torch.equal(t2, t)
