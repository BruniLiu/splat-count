"""由人头坐标生成密度图。

D(x) = sum_i G(x; p_i, sigma_i)，每个核在图像范围内离散归一化为 1，
因此 sum_x D(x) 等于界内标注人数，边界处不丢人。
fixed:    sigma = 15（CSRNet 在 Part B 的设置）
adaptive: sigma_i = 0.3 * 到最近 3 个邻居的平均距离（MCNN/CSRNet 在 Part A 的设置）
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from dataset import DENSITY, image_path, in_bounds, list_stems, load_points

FIXED_SIGMA, BETA, K = 15.0, 0.3, 3
SIGMA_MIN, SIGMA_MAX = 1.0, 50.0  # 下限防重复点 sigma=0，上限防孤立点核过大
TRUNCATE = 4.0


def adaptive_sigmas(points):
    n = len(points)
    if n < 2:
        return np.full(n, FIXED_SIGMA)
    k = min(K, n - 1)
    dist = cKDTree(points).query(points, k=k + 1)[0][:, 1:]
    return BETA * dist.mean(1)


def render(points, sigmas, h, w):
    """points 必须在界内。二维高斯可分离，逐点在截断窗口内累加。"""
    out = np.zeros((h, w), np.float64)
    for (x, y), s in zip(points, sigmas):
        r = int(np.ceil(TRUNCATE * s))
        cx, cy = int(x), int(y)
        xs = np.arange(max(cx - r, 0), min(cx + r + 1, w))
        ys = np.arange(max(cy - r, 0), min(cy + r + 1, h))
        # 像素 j 的中心为 j + 0.5
        gx = np.exp(-((xs + 0.5 - x) ** 2) / (2 * s * s))
        gy = np.exp(-((ys + 0.5 - y) ** 2) / (2 * s * s))
        out[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] += np.outer(gy / gy.sum(), gx / gx.sum())
    return out.astype(np.float32)


def process(job):
    part, kind, folder, stem = job
    w, h = Image.open(image_path(part, folder, stem)).size
    pts = load_points(part, folder, stem)
    inside = pts[in_bounds(pts, h, w)]
    raw = adaptive_sigmas(inside) if kind == "adaptive" else np.full(len(inside), FIXED_SIGMA)
    den = render(inside, np.clip(raw, SIGMA_MIN, SIGMA_MAX), h, w)
    path = DENSITY / f"{part}_{kind}" / folder / f"{stem}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, den)
    err = abs(den.sum(dtype=np.float64) - len(inside))
    return part, kind, len(pts), len(inside), err, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    for part, kind in (("A", "adaptive"), ("A", "fixed"), ("B", "fixed")):
        jobs = [(part, kind, f, s) for f in ("train", "test") for s in list_stems(part, f)]
        with ProcessPoolExecutor(args.workers) as ex:
            res = list(ex.map(process, jobs, chunksize=4))
        raw = np.concatenate([r[5] for r in res])
        print(f"{part}_{kind}: images={len(res)} official={sum(r[2] for r in res)} "
              f"in_bounds={sum(r[3] for r in res)} max_sum_error={max(r[4] for r in res):.2e} "
              f"sigma p5/50/95/max={np.percentile(raw, [5, 50, 95, 100]).round(2)} "
              f"clipped low={(raw < SIGMA_MIN).sum()} high={(raw > SIGMA_MAX).sum()}")


if __name__ == "__main__":
    main()
