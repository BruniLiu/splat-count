"""论文插图的统一样式与拼图工具。

所有图都按版心实际尺寸出图（A4，左右边距 25 mm，版心宽 160 mm），LaTeX 中按原尺寸插入、不再缩放，
因此图中字号就是印刷字号：正文 9.5 pt、刻度 9 pt、栏目标题 10 pt，与五号（10.5 bp）图注接近。
字体与正文一致：中文 FandolSong，英文与数字 TeX Gyre Termes（Times 同款）。
每张图同时输出 PDF（文字为矢量，论文使用）和 PNG（预览、提交可视化图）。
"""
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from dataset import ROOT

FIG = ROOT / "results" / "figures"
TEXT_W = 160 / 25.4  # 版心宽，英寸

# 分类色取已验证调色板的前三槽（散点图等全两两比较的场合最多三类）
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, EDGE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
METHODS = {"hog": ("HOG+SVM", ORANGE), "yolo": ("YOLOv8", AQUA), "csr": ("CSRNet", BLUE)}
TP_C, FP_C = BLUE, ORANGE  # 图像上的检测框：与人头匹配 / 未匹配
PT_C = "#ec4647"           # 图像上的人头标注点
CMAP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced",
                                                  "#1b64be", "#0e3d7e"])
# 发散色：蓝（少计）- 灰白中点 - 红（多计）
DIVERGE = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#338ced", "#cce3fd", "#efefef",
                                                    "#f9c4c4", "#ec4647", "#8f1d1e"])

# 只注册常规体：Fandol 的常规体与粗体在 matplotlib 中字重相同，同时注册时取哪个取决于文件列表顺序，不确定
for _f in font_manager.findSystemFonts() + font_manager.findSystemFonts(
        "/usr/share/texlive/texmf-dist/fonts/opentype/public/fandol"):
    if _f.endswith(("texgyretermes-regular.otf", "FandolSong-Regular.otf")):
        font_manager.fontManager.addfont(_f)
FONT = {"font.family": ["TeX Gyre Termes", "FandolSong"], "mathtext.fontset": "stix",
        "axes.unicode_minus": False}
RC = {**FONT, "font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5, "xtick.labelsize": 9,
      "ytick.labelsize": 9, "legend.fontsize": 9, "axes.edgecolor": EDGE, "axes.labelcolor": INK,
      "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "axes.linewidth": 0.6,
      "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
      "ytick.minor.width": 0.4, "xtick.major.size": 3, "ytick.major.size": 3,
      "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
      "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "legend.handlelength": 1.6,
      "lines.linewidth": 1.4, "savefig.dpi": 300, "pdf.fonttype": 3, "pdf.compression": 9}
plt.rcParams.update(RC)
HEAD = dict(fontsize=10, color=INK)  # 栏目标题


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(FIG / f"{name}.pdf")


def panel_grid(col_w, row_h, wgap=0.03, hgap=0.03, top=0.22, left=0.0, bottom=0.0, right=0.0):
    """按英寸精确排布的面板网格。col_w/row_h 为每列宽、每行高；wgap/hgap 可为标量或逐间隙列表。
    返回 fig 与 axes[r][c]，所有面板去掉刻度。"""
    nr, nc = len(row_h), len(col_w)
    wg = np.broadcast_to(wgap, (max(nc - 1, 1),))
    hg = np.broadcast_to(hgap, (max(nr - 1, 1),))
    W = left + sum(col_w) + wg[:nc - 1].sum() + right
    H = top + sum(row_h) + hg[:nr - 1].sum() + bottom
    fig = plt.figure(figsize=(W, H))
    xs = left + np.concatenate([[0], np.cumsum(np.asarray(col_w[:-1]) + wg[:nc - 1])])
    ys = H - top - np.cumsum(row_h) - np.concatenate([[0], np.cumsum(hg[:nr - 1])])
    axes = [[fig.add_axes([x / W, y / H, w / W, h / H]) for x, w in zip(xs, col_w)]
            for y, h in zip(ys, row_h)]
    for a in np.ravel(axes):
        blank(a)
    return fig, axes


def image_grid(aspects, ncols, width=TEXT_W, wgap=0.03, hgap=0.03, top=0.22, left=0.0, bottom=0.0):
    """等宽列的图像网格，每行高度按该行图像的高宽比 aspects[r] 确定。"""
    cw = (width - left - wgap * (ncols - 1)) / ncols
    return panel_grid([cw] * ncols, [cw * a for a in aspects], wgap, hgap, top, left, bottom)


def blank(a):
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(True); s.set_color(EDGE); s.set_linewidth(0.5)


def head(a, text):
    a.set_title(text, pad=3, **HEAD)


def tag(a, text, loc="lower left", fs=8.5):
    """在图像角上标注数字（半透明黑底白字）。"""
    x, ha = (0.015, "left") if "left" in loc else (0.985, "right")
    y, va = (0.02, "bottom") if "lower" in loc else (0.98, "top")
    a.text(x, y, text, transform=a.transAxes, ha=ha, va=va, fontsize=fs, color="white", zorder=10,
           bbox=dict(boxstyle="square,pad=0.2", fc=(0, 0, 0, 0.62), ec="none"))


def show(a, img, extent_hw=None, max_px=900, **kw):
    """显示图像；先按面板大小降采样以控制 PDF 体积，坐标仍用原图像素（便于叠加点和框）。"""
    h, w = extent_hw or img.shape[:2]
    s = max_px / max(img.shape[:2])
    if s < 1 and img.dtype != bool:
        img = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))),
                         interpolation=cv2.INTER_AREA)
    kw.setdefault("interpolation", "antialiased")
    a.imshow(img, extent=(0, w, h, 0), aspect="auto", **kw)
    a.set_xlim(0, w); a.set_ylim(h, 0)


def show_density(a, den, h, w, vmax, **kw):
    """密度图按平方根显示（稀疏处也可见），vmax 为对应原图分辨率的每像素密度。"""
    show(a, np.sqrt(np.clip(den / vmax, 0, 1)).astype(np.float32), (h, w), cmap=CMAP, vmin=0, vmax=1, **kw)


def points(a, pts, s=2.5):
    a.scatter(pts[:, 0], pts[:, 1], s=s, c=PT_C, edgecolors="white", linewidths=0.25, zorder=5)


def boxes(a, d, tp, lw=0.45, alpha=0.9):
    """先画未匹配框，再画匹配框，避免匹配框被大量误检框盖住。"""
    for want in (False, True):
        for (x, y, w, h), t in zip(d[:, :4], tp):
            if bool(t) == want:
                a.add_patch(plt.Rectangle((x, y), w, h, fill=False, lw=lw, alpha=alpha,
                                          ec=TP_C if t else FP_C, zorder=4 + want))


def box_legend(fig, y=0.0, extra=()):
    hs = [Line2D([], [], color=TP_C, lw=1.4, label="与人头标注匹配的框"),
          Line2D([], [], color=FP_C, lw=1.4, label="未匹配的框"),
          Line2D([], [], ls="", marker="o", ms=4, color=PT_C, mec="white", mew=0.3, label="人头标注"),
          *extra]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, y), ncols=len(hs), fontsize=9,
               handletextpad=0.5, columnspacing=1.6)
