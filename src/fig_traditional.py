"""传统方法部分的论文插图。python src/fig_traditional.py

hog_pipeline  Part B 测试集按人数 10%/50%/90% 分位取 3 幅图：Sobel 梯度 -> Otsu 阈值 -> 形态学 -> 检测（筛选前后）。
hog_svm       OpenCV 预训练行人 SVM 的正、负权重，以及三类窗口（正确检测、背景误检、密集人群）的 HOG 与加权 HOG。
filters       Part B 验证集人数中位数的图：三种噪声 x 四种滤波（PSNR/SSIM 相对无噪原图），以及直方图均衡与 CLAHE。
样例均按固定规则选取，不人工挑选。
"""
import json
import zlib

import cv2
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import hog_baseline as H
from dataset import ROOT, image_path, load_points
from figstyle import (BLUE, INK, INK2, ORANGE, TEXT_W, blank, box_legend, boxes, head, image_grid,
                      panel_grid, plt, points, save, show, tag)
from preprocess import PREPROCESS, add_noise, foreground_mask

DEV = json.loads((ROOT / "results" / "hog" / "dev.json").read_text())
MACROS = {}  # 正文引用的数字，写入 paper/traditional.tex
SVM = np.array(cv2.HOGDescriptor_getDefaultPeopleDetector(), np.float64).ravel()
W, BIAS = SVM[:-1], SVM[-1]
HOG = cv2.HOGDescriptor()  # 64x128 窗口，16x16 块，步长 8，8x8 单元，9 个无符号方向


def pick(part, split, q):
    """按标注人数稳定排序后取 q 分位处的图，返回 (folder, stem)。"""
    items = H.items_of(part, split)
    n = [len(load_points(part, *i)) for i in items]
    return items[np.argsort(n, kind="stable")[int(np.floor(q * (len(items) - 1) + 0.5))]]


# ---------------------------------------------------------------- 图：检测流程
def mask_steps(bgr):
    """复现 preprocess.foreground_mask 的中间结果：梯度幅值、Otsu 阈值与二值图、形态学结果。"""
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0.8)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    smooth = cv2.GaussianBlur(np.minimum(mag, 255), (0, 0), 5)
    t, otsu = cv2.threshold(smooth.astype(np.uint8), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    assert (m == foreground_mask(bgr)).all()
    return mag, t, otsu, m


def fig_pipeline():
    fin = DEV["B"]["final"]
    rows = [pick("B", "test", q) for q in (0.1, 0.5, 0.9)]
    imgs = [cv2.imread(str(image_path("B", *i)), cv2.IMREAD_COLOR) for i in rows]
    fig, ax = image_grid([b.shape[0] / b.shape[1] for b in imgs], 6, top=0.21, bottom=0.27)
    for a, t in zip(ax[0], ("(a) 原图与标注", "(b) 梯度幅值", "(c) Otsu 阈值", "(d) 形态学运算",
                            "(e) 未筛选", "(f) 前景筛选")):
        head(a, t)
    out = []
    for row, (folder, stem), bgr in zip(ax, rows, imgs):
        rgb, pts = bgr[..., ::-1], load_points("B", folder, stem)
        mag, t, otsu, m = mask_steps(bgr)
        show(row[0], rgb); points(row[0], pts); tag(row[0], f"标注 {len(pts)} 人", fs=8)
        show(row[1], np.clip(mag / np.percentile(mag, 99), 0, 1), cmap="gray_r", vmin=0, vmax=1)
        show(row[2], otsu.astype(np.float32), cmap="gray_r", vmin=0, vmax=1.6)
        tag(row[2], f"阈值 {t:.0f}", fs=8)
        faded = (rgb * 0.3 + 255 * 0.7).astype(np.uint8)
        faded[m > 0] = rgb[m > 0]
        show(row[3], faded)
        tag(row[3], f"前景占 {100 * m.mean():.0f}%", fs=8)
        for a, masked in ((row[4], False), (row[5], True)):
            d, tp = H.final_boxes("B", folder, stem, fin, masked=masked)
            show(a, rgb); boxes(a, d, tp)
            tag(a, f"检出 {len(d)} / 匹配 {tp.sum()}", fs=8)
            out.append((stem, masked, len(d), int(tp.sum()), len(pts)))
    box_legend(fig)
    save(fig, "hog_pipeline")
    print("流程图样例（图, 是否筛选, 检出, 匹配, 标注）:", out)
    return rows


# ---------------------------------------------------------------- 图：HOG 与 SVM 权重
def per_cell(v):
    """3780 维 -> (16, 8, 9)：每个单元在所属各块中的分量相加。
    OpenCV 的块与块内单元均按 x 优先排列，方向 bin k 对应梯度方向 (k+0.5)*20 度（已用合成图验证）。"""
    v = v.reshape(7, 15, 2, 2, 9)
    out = np.zeros((16, 8, 9))
    for dx in (0, 1):
        for dy in (0, 1):
            out[dy:dy + 15, dx:dx + 7] += v[:, :, dx, dy].transpose(1, 0, 2)
    return out


def glyph(a, cells, vmax, lw=0.65):
    """每个单元画 9 条线段，方向为边缘方向（垂直于梯度），亮度正比于数值。"""
    a.set_facecolor("black")
    segs, cols = [], []
    for (y, x, k), v in np.ndenumerate(np.clip(cells / vmax, 0, 1)):
        if v > 0.03:
            th = np.deg2rad((k + 0.5) * 20 + 90)
            dx, dy = 0.46 * np.cos(th), 0.46 * np.sin(th)
            segs.append([(x + 0.5 - dx, y + 0.5 - dy), (x + 0.5 + dx, y + 0.5 + dy)])
            cols.append((1, 1, 1, v))
    a.add_collection(LineCollection(segs, colors=cols, linewidths=lw, capstyle="round"))
    a.set_xlim(0, 8); a.set_ylim(16, 0)


def sub(a, text):
    a.set_title(text, pad=2, fontsize=9, color=INK)


def window(bgr, x, y, w, h):
    """把原图中的框 (x, y, w, h) 缩放成检测器看到的 64x128 窗口并计算 HOG；四周各带 8 像素上下文，
    使窗口边缘的梯度与整图滑窗时一致。返回窗口图像、描述子与 SVM 得分。"""
    sx, sy, pad = w / 64, h / 128, 8
    x0, y0 = int(round(x - pad * sx)), int(round(y - pad * sy))
    x1, y1 = int(round(x + w + pad * sx)), int(round(y + h + pad * sy))
    big = cv2.copyMakeBorder(bgr, 64, 64, 64, 64, cv2.BORDER_REPLICATE)
    crop = cv2.resize(big[y0 + 64:y1 + 64, x0 + 64:x1 + 64], (64 + 2 * pad, 128 + 2 * pad),
                      interpolation=cv2.INTER_LINEAR)
    d = HOG.compute(crop, (8, 8), (0, 0), ((pad, pad),)).ravel().astype(np.float64)
    return crop[pad:-pad, pad:-pad, ::-1], d, float(d @ W + BIAS)


def fig_hog_svm(rows):
    # 正确检测与背景误检：取流程图 3 幅图中得分最高的匹配框，以及框内没有任何标注点的最高分未匹配框
    fin, best, dense = DEV["B"]["final"], {}, (-1,)
    for folder, stem in rows:
        bgr, pts = cv2.imread(str(image_path("B", folder, stem))), load_points("B", folder, stem)
        d, tp = H.final_boxes("B", folder, stem, fin)
        inside = [((pts[:, 0] >= x) & (pts[:, 0] < x + w) & (pts[:, 1] >= y - h) & (pts[:, 1] < y + h)).any()
                  for x, y, w, h in d[:, :4]]
        hgt, wid = bgr.shape[:2]
        for x in range(0, wid - 64 + 1, 4):
            for y in range(0, hgt - 128 + 1, 4):
                c = int(((pts[:, 0] >= x) & (pts[:, 0] < x + 64) & (pts[:, 1] >= y) & (pts[:, 1] < y + 128)).sum())
                if c > dense[0]:
                    dense = (c, bgr, (x, y, 64, 128), stem)
        for i in range(len(d)):
            k = "tp" if tp[i] else ("fp" if not inside[i] else None)
            if k and d[i, 4] > best.get(k, (-np.inf,))[0]:
                best[k] = (d[i, 4], bgr, d[i, :4], stem)
    # 密集人群：同组图像中（Part B 配置不放大，最小窗口即 64x128）标注点最多的窗口位置
    wins = [("正确检测", *window(best["tp"][1], *best["tp"][2])),
            ("误检", *window(best["fp"][1], *best["fp"][2])),
            ("密集人群", *window(dense[1], *dense[2]))]
    for k, (_, _, d, sc) in zip(("Tp", "Fp", "Dense"), wins):
        MACROS[f"Win{k}Score"] = f"{sc:+.2f}".replace("-", "$-$")
        MACROS[f"Win{k}Pos"], MACROS[f"Win{k}Neg"] = f"{d @ np.maximum(W, 0):.1f}", f"{d @ np.maximum(-W, 0):.1f}"
    MACROS["WinDenseHeads"] = dense[0]
    MACROS["HogThrB"] = f"{fin['by_MAE']['thr']:.1f}".replace("-", "$-$")
    print("窗口：", [(n, round(s, 2)) for n, _, _, s in wins], "检测器原始得分 TP/FP:",
          round(float(best["tp"][0]), 2), round(float(best["fp"][0]), 2), "来源", best["tp"][3], best["fp"][3],
          "框", best["tp"][2], best["fp"][2], "密集窗口", dense[3], dense[2], dense[0], "人")

    wp, wn = np.maximum(W, 0), np.maximum(-W, 0)
    weighted = [(per_cell(d * wp), per_cell(d * wn)) for _, _, d, _ in wins]
    vw = max(c.max() for pair in weighted for c in pair)
    n, g_in, g_out = 14, 0.03, 0.14
    gaps = [g_in, g_out] + ([g_in] * 3 + [g_out]) * 2 + [g_in] * 3
    cw = (TEXT_W - sum(gaps)) / n
    fig, ax = panel_grid([cw] * n, [2 * cw], wgap=gaps, top=0.5)
    ax = ax[0]
    glyph(ax[0], per_cell(wp), per_cell(wp).max()); sub(ax[0], "$w^{+}$")
    glyph(ax[1], per_cell(wn), per_cell(wn).max()); sub(ax[1], "$w^{-}$")
    groups = [(0, 1, "SVM 权重")]
    for j, ((name, img, d, s), (cp, cn)) in enumerate(zip(wins, weighted)):
        a = ax[2 + 4 * j: 6 + 4 * j]
        show(a[0], img); sub(a[0], "窗口")
        glyph(a[1], per_cell(d), per_cell(d).max()); sub(a[1], "HOG")
        glyph(a[2], cp, vw); sub(a[2], r"$\odot\, w^{+}$")
        glyph(a[3], cn, vw); sub(a[3], r"$\odot\, w^{-}$")
        groups.append((2 + 4 * j, 5 + 4 * j, f"{name}：得分 {s:+.2f}".replace("-", "−")))
    for i, j, text in groups:
        p0, p1 = ax[i].get_position(), ax[j].get_position()
        y = p0.y1 + 0.2 / fig.get_figheight()
        fig.add_artist(Line2D([p0.x0, p1.x1], [y, y], color=INK2, lw=0.6))
        fig.text((p0.x0 + p1.x1) / 2, y + 0.04 / fig.get_figheight(), text, ha="center", va="bottom",
                 fontsize=10, color=INK)
    save(fig, "hog_svm")


# ---------------------------------------------------------------- 图：去噪与对比度增强
def fig_filters():
    folder, stem = pick("B", "val", 0.5)
    bgr, pts = cv2.imread(str(image_path("B", folder, stem))), load_points("B", folder, stem)
    seed = zlib.crc32(f"B{folder}{stem}".encode())  # 与 hog_baseline.detect 的加噪种子相同
    cw_px, ch_px = 256, 128
    hgt, wid = bgr.shape[:2]
    cnt = {(x, y): int(((pts[:, 0] >= x) & (pts[:, 0] < x + cw_px) & (pts[:, 1] >= y) &
                        (pts[:, 1] < y + ch_px)).sum())
           for x in range(0, wid - cw_px + 1, 16) for y in range(0, hgt - ch_px + 1, 16)}
    x0, y0 = max(cnt, key=cnt.get)
    crop = lambda im: im[y0:y0 + ch_px, x0:x0 + cw_px, ::-1]
    gray = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    noises = [("clean", "无噪声"), ("gauss20", "高斯噪声\nσ=20"), ("sp5", "椒盐噪声\n5%")]
    filters = [("none", "输入"), ("gaussian3", "高斯 3×3"), ("gaussian5", "高斯 5×5"), ("median3", "中值 3×3"),
               ("bilateral", "双边滤波")]
    left = 0.36
    cw = (TEXT_W - left - 0.03 * 4) / 5
    fig, ax = panel_grid([cw] * 5, [cw / 2] * 4, wgap=0.03, hgap=[0.03, 0.03, 0.3], top=0.21, left=left,
                         bottom=0.42)
    for a, (_, t) in zip(ax[0], filters):
        head(a, t)
    table = {}
    for row, (nk, nname) in zip(ax, noises):
        noisy = add_noise(bgr, nk, seed)
        row[0].set_ylabel(nname, fontsize=9, color=INK, labelpad=4)
        for a, (fk, _) in zip(row, filters):
            out = PREPROCESS[fk](noisy)
            show(a, crop(out), interpolation="nearest")
            if nk == "clean" and fk == "none":
                tag(a, "原图", fs=8)
                continue
            p = peak_signal_noise_ratio(bgr, out, data_range=255)
            s = structural_similarity(gray(bgr), gray(out), data_range=255)
            table[f"{nk}/{fk}"] = (round(p, 2), round(s, 3))
            MACROS[f"Psnr{nk.capitalize()}{fk.capitalize()}".replace("5", "Five").replace("3", "Three")
                   .replace("2", "").replace("0", "")] = f"{p:.1f}"
            tag(a, f"{p:.1f} dB / {s:.3f}", fs=8)
    # 对比度增强：只作用于 Lab 的亮度通道
    row = ax[3]
    row[0].set_ylabel("对比度\n增强", fontsize=9, color=INK, labelpad=4)
    lum = {}
    for a, (k, t) in zip(row, (("none", "原图"), ("hist_eq", "直方图均衡"), ("clahe", "CLAHE"))):
        out = PREPROCESS[k](bgr)
        show(a, crop(out), interpolation="nearest"); head(a, t)
        lum[t] = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)[..., 0].ravel()
    p3, p4 = row[3].get_position(), row[4].get_position()
    row[3].set_visible(False); row[4].set_visible(False)
    fw, fh = fig.get_size_inches()
    h = fig.add_axes([p3.x0 + 0.12 / fw, p3.y0, p4.x1 - p3.x0 - 0.3 / fw, p3.height])
    bins = np.arange(0, 257, 4)
    for (t, v), c in zip(lum.items(), (INK2, BLUE, ORANGE)):
        hist, _ = np.histogram(v, bins)
        h.stairs(hist / hist.sum() * 100, bins, color=c, lw=1.2, label=t)
    h.set(xlim=(0, 256), xticks=[0, 50, 100, 150, 200, 250], yticks=[])
    h.set_ylim(0, h.get_ylim()[1] * 1.45)
    h.set_xlabel("亮度 L（整幅图）", labelpad=2)
    h.spines["left"].set_visible(False)
    h.legend(loc="upper center", ncols=3, fontsize=8.5, handlelength=1.0, borderaxespad=0.1, columnspacing=1.0)
    head(h, "亮度直方图")
    save(fig, "filters")
    print("去噪图样例", stem, "裁剪", (x0, y0), "PSNR/SSIM", table)


if __name__ == "__main__":
    rows = fig_pipeline()
    fig_hog_svm(rows)
    fig_filters()
    (ROOT / "paper" / "traditional.tex").write_text(
        "% 由 src/fig_traditional.py 生成\n" + "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in MACROS.items()))
    print(MACROS)
