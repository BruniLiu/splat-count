import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import hog_baseline as H


def rand_dets(rng, n=150):
    d = np.column_stack([rng.uniform(0, 300, (n, 2)), np.zeros((n, 2)), rng.uniform(-.6, 1.5, n), rng.random(n)])
    d[:, 2] = rng.uniform(20, 60, n); d[:, 3] = 2 * d[:, 2]
    return d.astype(np.float32)


def test_nms_basic():
    d = np.array([[0, 0, 10, 20, .5, 1], [1, 0, 10, 20, .9, 1], [50, 0, 10, 20, .1, 1]], np.float32)
    assert np.allclose(H.nms(d, .5)[:, 4], [.9, .1])


def test_match_is_one_to_one():
    box = [0, 0, 64, 128, 1, 1]
    d = np.array([box, box], np.float32)
    assert H.match_flags(d, np.array([[32, H.HEAD_Y * 128]])).tolist() == [True, False]
    assert not H.match_flags(d, np.array([[32, 100.0]])).any()


def test_curve_equals_bruteforce():
    """一次性扫阈值的结果须与逐阈值重新做 NMS 和匹配一致。"""
    rng = np.random.default_rng(0)
    d, pts = rand_dets(rng), rng.uniform(0, 300, (60, 2))
    got = H.curve((d, pts, 300, False))
    for a, iou in enumerate(H.NMS_IOUS):
        for b, t in enumerate(H.THRESHOLDS):
            k = H.nms(d[d[:, 4] >= t - 1e-6], iou)
            assert got[a, b, :2].tolist() == [len(k), H.match_flags(k, pts).sum()]
