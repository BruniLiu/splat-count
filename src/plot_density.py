"""图：标注点 -> 自适应 sigma -> 固定核与自适应核密度图。python src/plot_density.py

样例按测试集人数分位数选取：Part B 中位数，Part A 中位数与 90% 分位。
Part B 的自适应核只为对比而临时生成（训练用固定核）。
"""
import numpy as np
from matplotlib.collections import EllipseCollection

from dataset import DENSITY, image_path, in_bounds, load_image, load_points
from density import FIXED_SIGMA, SIGMA_MAX, SIGMA_MIN, adaptive_sigmas, render
from figstyle import BLUE, CMAP, FONT, head, image_grid, points, save, show, show_density, tag  # noqa: F401
from fig_traditional import pick


def main():
    rows = [("B", *pick("B", "test", 0.5)), ("A", *pick("A", "test", 0.5)), ("A", *pick("A", "test", 0.9))]
    imgs = [load_image(image_path(p, f, s)) for p, f, s in rows]
    fig, ax = image_grid([im.shape[0] / im.shape[1] for im in imgs], 4, top=0.21)
    for a, t in zip(ax[0], ("(a) 图像与标注", "(b) 自适应 σ（圆半径）", f"(c) 固定核 σ={FIXED_SIGMA:.0f}",
                            "(d) 自适应核")):
        head(a, t)
    for row, (p, folder, stem), img in zip(ax, rows, imgs):
        h, w = img.shape[:2]
        pts = load_points(p, folder, stem)
        inside = pts[in_bounds(pts, h, w)]
        sig = np.clip(adaptive_sigmas(inside), SIGMA_MIN, SIGMA_MAX)
        fixed = np.load(DENSITY / f"{p}_fixed" / folder / f"{stem}.npy")
        adapt = (np.load(DENSITY / f"{p}_adaptive" / folder / f"{stem}.npy") if p == "A"
                 else render(inside, sig, h, w))
        show(row[0], img); points(row[0], pts, s=1.0 if len(pts) > 300 else 2.5); tag(row[0], f"Part {p}：标注 {len(pts)} 人", fs=8)
        show(row[1], (img.mean(2) * 0.45 + 255 * 0.55).astype(np.uint8), cmap="gray", vmin=0, vmax=255)
        row[1].add_collection(EllipseCollection(2 * sig, 2 * sig, 0, units="xy", offsets=inside,
                                                offset_transform=row[1].transData, facecolors="none",
                                                edgecolors=BLUE, linewidths=0.45))
        tag(row[1], f"σ 中位数 {np.median(sig):.1f} 像素", fs=8)
        vmax = max(np.percentile(fixed, 99.9), np.percentile(adapt, 99.9))
        for a, d in ((row[2], fixed), (row[3], adapt)):
            show_density(a, d, h, w, vmax)
            tag(a, f"积分 {d.sum(dtype=np.float64):.1f}", fs=8)
    save(fig, "density_maps")


if __name__ == "__main__":
    main()
