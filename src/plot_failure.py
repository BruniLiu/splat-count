"""失败案例图：CSRNet 在 Part A 上的三类误差来源，并输出论文中的数字宏 paper/failure.tex。

python src/plot_failure.py
行：IMG_1、IMG_101（树叶纹理误判）、IMG_8（极密集区域漏计）、IMG_173（标注不一致，训练集中的同一照片为 IMG_2）。
列：图像与标注、真值密度、CSRNet 预测、误差（预测 - 真值，按 8x8 块求和后轻度平滑显示）。
"""
import json

import numpy as np
from scipy.ndimage import gaussian_filter

from dataset import DENSITY, ROOT, image_path, load_image, load_points, pool_density
from evaluate import load_model, predict
from figstyle import DIVERGE, INK, head, image_grid, points, save, show, show_density, tag

FAR = 48  # 距最近标注超过该像素数视为无人区
CASES = [("IMG_1", "One", "树叶误判"), ("IMG_101", "OneOOne", "树叶误判"), ("IMG_8", None, "密集区漏计"),
         ("IMG_173", None, "标注不一致")]
DUP_TRAIN = "IMG_2"  # 与测试集 IMG_173 为同一照片，已从训练集删除


def main():
    model = load_model(json.loads((ROOT / "results" / "csrnet_selected.json").read_text())["A"])[0]
    imgs = [load_image(image_path("A", "test", s)) for s, _, _ in CASES]
    fig, ax = image_grid([im.shape[0] / im.shape[1] for im in imgs], 4, left=0.24, top=0.21)
    for a, t in zip(ax[0], ("(a) 图像与标注", "(b) 真值密度图", "(c) CSRNet 预测", "(d) 误差：预测 − 真值")):
        head(a, t)
    macros = [rf"\newcommand{{\GtDupTrain}}{{{len(load_points('A', 'train', DUP_TRAIN))}}}"]
    for row, (stem, name, kind), img in zip(ax, CASES, imgs):
        pts, (h, w) = load_points("A", "test", stem), img.shape[:2]
        q = predict(model, img).cpu().numpy()
        ph, pw = q.shape[0] * 8, q.shape[1] * 8
        den = np.load(DENSITY / "A_adaptive" / "test" / f"{stem}.npy")
        gt8 = pool_density(np.pad(den, ((0, ph - h), (0, pw - w))))
        if name:
            yy, xx = np.mgrid[:q.shape[0], :q.shape[1]] * 8 + 4
            dist = np.sqrt((xx[..., None] - pts[:, 0]) ** 2 + (yy[..., None] - pts[:, 1]) ** 2).min(-1)
            macros.append(rf"\newcommand{{\Far{name}}}{{{q[dist > FAR].sum():.0f}}}")
        row[0].set_ylabel(kind, fontsize=9.5, color=INK, labelpad=4)
        show(row[0], img); points(row[0], pts, s=1.0 if len(pts) > 300 else 2.0)
        tag(row[0], f"{stem}：标注 {len(pts)} 人", fs=8)
        if stem == "IMG_173":
            tag(row[0], f"训练集副本标注 {len(load_points('A', 'train', DUP_TRAIN))} 人", loc="upper left", fs=8)
        vmax = np.percentile(den, 99.5)
        show_density(row[1], den, h, w, vmax); tag(row[1], f"{den.sum(dtype=np.float64):.0f}", fs=8)
        show_density(row[2], q / 64, ph, pw, vmax); tag(row[2], f"{q.sum():.0f}", fs=8)
        err = q - gt8
        sm = gaussian_filter(err, 1.0)
        v = np.percentile(np.abs(sm), 99.5)
        show(row[3], sm.astype(np.float32), (ph, pw), cmap=DIVERGE, vmin=-v, vmax=v)
        tag(row[3], f"多计 {err[err > 0].sum():.0f}，少计 {-err[err < 0].sum():.0f}", fs=8)
        for a in row[2:]:
            a.set_xlim(0, w); a.set_ylim(h, 0)
    save(fig, "failure_cases")
    (ROOT / "paper" / "failure.tex").write_text("\n".join(macros) + "\n")
    print(macros)


if __name__ == "__main__":
    main()
