import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train_csrnet as T

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 GPU")


def test_scaled_batch_mass_and_alignment():
    """在图像上画亮点、密度图同位置放 1；缩放裁剪后两者位置一致，且人数守恒。"""
    d = T.GPUData.__new__(T.GPUData)
    rng = np.random.default_rng(0)
    img, den = torch.zeros(3, 800, 800), torch.zeros(1, 800, 800)
    for y, x in rng.integers(20, 780, (30, 2)):
        img[:, y - 4:y + 5, x - 4:x + 5] = 1
        den[0, y - 4:y + 5, x - 4:x + 5] += 1 / 81
    d.img, d.full, d.side = [img.half().cuda()], [den.cuda()], [800]
    for _ in range(60):
        x, t = d.batch_scaled([0], 400, rng)
        assert x.shape == (1, 3, 400, 400) and t.shape == (1, 1, 50, 50)
        assert t.sum() <= 30 + 1e-3
        a = torch.nn.functional.avg_pool2d(x[:, :1], 8).flatten()
        b = t.flatten()
        if b.sum() > 3:
            assert torch.corrcoef(torch.stack([a, b]))[0, 1] > 0.85


def test_scaled_batch_full_image_keeps_count():
    d = T.GPUData.__new__(T.GPUData)
    den = torch.rand(1, 400, 400).cuda()
    d.img, d.full, d.side = [torch.zeros(3, 400, 400).half().cuda()], [den], [400]
    rng, hit = np.random.default_rng(1), 0
    for _ in range(40):
        _, t = d.batch_scaled([0], 400, rng)
        hit += abs(t.sum() - den.sum()).item() < 1  # k=8 时取整图
    assert hit > 0


def test_gray():
    x = torch.randn(3, 8, 8)
    g = T.to_gray(x)
    raw = g * torch.tensor(T.STD).view(3, 1, 1) + torch.tensor(T.MEAN).view(3, 1, 1)
    assert torch.allclose(raw[0], raw[1], atol=1e-5) and torch.allclose(raw[1], raw[2], atol=1e-5)
