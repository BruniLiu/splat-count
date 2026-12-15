import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset import (DENSITY, SPLITS, CrowdDataset, image_path, in_bounds, list_stems, load_image,
                     load_points, pool_density)
from density import adaptive_sigmas, render


def test_render_matches_scipy_interior():
    ref = np.zeros((101, 121)); ref[50, 60] = 1
    got = render(np.array([[60.5, 50.5]]), [5.0], 101, 121)  # 像素 (60,50) 的中心
    assert np.abs(got - gaussian_filter(ref, 5.0, truncate=4.0)).max() < 1e-7


def test_render_preserves_mass_at_border_and_overlap():
    pts = np.array([[0, 0], [99.99, 79.99], [50, 40], [50, 40], [0, 79.5]])
    assert render(pts, [15.0] * 5, 80, 100).sum(dtype=np.float64) == pytest.approx(5, abs=1e-5)


def test_axis_order():
    d = render(np.array([[90.5, 10.5]]), [2.0], 40, 120)
    assert np.unravel_index(d.argmax(), d.shape) == (10, 90)


def test_adaptive_sigma():
    pts = np.array([[0, 0], [10, 0], [0, 10], [10, 10]], float)
    assert np.allclose(adaptive_sigmas(pts), 0.3 * (20 + 10 * 2 ** 0.5) / 3)


def test_pool_preserves_count():
    d = np.random.default_rng(0).random((64, 48))
    assert pool_density(d).shape == (8, 6) and pool_density(d).sum() == pytest.approx(d.sum())


def test_splits_disjoint_and_no_leak():
    sp = json.loads(SPLITS.read_text())
    for part in "AB":
        tr, va = set(sp[part]["train"]), set(sp[part]["val"])
        removed = {a for a, _ in sp[part]["removed_duplicates_of_test"]}
        assert not tr & va and not removed & (tr | va)
        assert tr | va | removed == set(list_stems(part, "train"))
        assert sp[part]["test"] == list_stems(part, "test")
        for a, b in sp[part]["duplicates_within_train"]:
            assert {a, b} <= tr


@pytest.mark.parametrize("part,kind", [("A", "adaptive"), ("A", "fixed"), ("B", "fixed")])
def test_saved_density(part, kind):
    for folder in ("train", "test"):
        for s in list_stems(part, folder):
            d = np.load(DENSITY / f"{part}_{kind}" / folder / f"{s}.npy")
            h, w = load_image(image_path(part, folder, s)).shape[:2]
            assert d.shape == (h, w) and d.min() >= 0
            n = in_bounds(load_points(part, folder, s), h, w).sum()
            assert abs(d.sum(dtype=np.float64) - n) < 1e-2


def test_dataset_items():
    torch.manual_seed(0)
    ds = CrowdDataset("A", "train", "adaptive", crop=400)  # 含短边小于 400 的图
    for i in range(len(ds)):
        x, d, c = ds[i]
        assert x.shape == (3, 400, 400) and d.shape == (1, 50, 50)
        assert float(d.sum()) == pytest.approx(float(c), abs=1e-2)
    ds = CrowdDataset("A", "val", "adaptive")
    for i in range(len(ds)):
        x, d, c = ds[i]
        assert x.shape[1] == d.shape[1] * 8 and x.shape[2] == d.shape[2] * 8
        assert float(c) == len(load_points("A", *ds.items[i]))
