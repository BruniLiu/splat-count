"""检测方法在密集人群中的失效：人头标注被召回的比例随局部间距的变化。python src/fig_recall.py

局部间距 = 标注点到最近 3 个标注点的平均距离（自适应核 sigma 的 1/0.3），反映人头大小与拥挤程度。
标注点是否被召回，取决于它是否与某个保留框一一匹配，匹配规则与计算 F1 时相同。
HOG+SVM 与 YOLOv8 都用按开发集 MAE 选出的配置；YOLOv8 需先运行 yolo_baseline.py test。
同时输出论文中的数字宏 paper/recall.tex。
"""
import json

import numpy as np
from scipy.spatial import cKDTree

import hog_baseline as H
from dataset import ROOT, load_points
from figstyle import EDGE, INK2, METHODS, TEXT_W, plt, save

RES = ROOT / "results"
EDGES = np.array([0, 5, 10, 20, 40, 80, 160, np.inf])  # 间距分组（像素）
LABELS = ["<5", "5–10", "10–20", "20–40", "40–80", "80–160", ">160"]


def greedy(heads, tol, pts):
    """与 hog_baseline.match_flags 相同的贪心一对一匹配，另外返回每个标注点是否被匹配。"""
    tp, used = np.zeros(len(heads), bool), np.zeros(len(pts), bool)
    for i, ((hx, hy), r) in enumerate(zip(heads, tol)):
        dist = np.hypot(pts[:, 0] - hx, pts[:, 1] - hy)
        dist[used] = np.inf
        j = int(dist.argmin())
        if dist[j] <= r:
            tp[i] = used[j] = True
    return tp, used


def hog_dets(p):
    fin = json.loads((RES / "hog" / "dev.json").read_text())[p]["final"]
    c, by = {**H.BASE, **{k: v for k, v in fin["config"].items() if k != "masked"}}, fin["by_MAE"]
    z = np.load(H.CACHE / f"{p}_test_{c['pre']}_{c['noise']}_u{c['up']}_s{c['stride']}_m{c['step']}.npz")
    out = []
    for d in np.split(z["d"], np.cumsum(z["n"])[:-1]):
        if fin["config"].get("masked"):
            d = d[d[:, 5] >= H.MASK_COVER]
        d = H.nms(d, by["nms"])
        d = d[d[:, 4] >= by["thr"] - 1e-6]
        heads = np.column_stack([d[:, 0] + d[:, 2] / 2, d[:, 1] + H.HEAD_Y * d[:, 3]])
        out.append((d, heads, H.MATCH_TOL * d[:, 2]))
    return out, H.match_flags


def yolo_dets(p, cfg):
    saved = H.THRESHOLDS, H.NMS_IOUS
    import yolo_baseline as Y  # 导入会改写 H 的阈值网格，取完即恢复
    H.THRESHOLDS, H.NMS_IOUS = saved
    out = []
    for d in Y.detections(p, "test", cfg["size"])[1]:
        d = H.nms(d, cfg["nms"])
        d = d[d[:, 4] >= cfg["thr"] - 1e-6]
        heads = np.column_stack([d[:, 0] + d[:, 2] / 2, d[:, 1] + np.minimum(Y.HEAD_W * d[:, 2], d[:, 3] / 2)])
        out.append((d, heads, Y.TOL_W * d[:, 2]))
    return out, Y.match_flags


def main():
    yf = RES / "yolo" / "test.json"
    yolo = json.loads(yf.read_text()) if yf.exists() else None
    fig, ax = plt.subplots(2, 2, figsize=(TEXT_W, 3.6), height_ratios=[1, 0.42], sharex=True,
                           layout="constrained")
    macros, summary = [], {}
    for j, p in enumerate("AB"):
        items = H.items_of(p, "test")
        pts = [load_points(p, *i) for i in items]
        space = np.concatenate([cKDTree(q).query(q, k=4)[0][:, 1:].mean(1) for q in pts])
        b = np.digitize(space, EDGES) - 1
        n = np.bincount(b, minlength=len(LABELS))
        methods = [("hog", hog_dets(p))]
        if yolo:
            methods.append(("yolo", yolo_dets(p, yolo[p]["by_MAE"])))
        summary[p] = {"n": n.tolist()}
        for k, (dets, ref) in methods:
            hit = []
            for (d, heads, tol), q in zip(dets, pts):
                tp, used = greedy(heads, tol, q)
                assert (tp == ref(d, q)).all()  # 与原匹配函数逐框一致
                hit.append(used)
            hit = np.concatenate(hit)
            rec = np.array([hit[b == i].mean() if n[i] >= 30 else np.nan for i in range(len(LABELS))])
            name, c = METHODS[k]
            ax[0, j].plot(np.arange(len(LABELS)), 100 * rec, "o-", color=c, ms=5, mec="white", mew=0.8,
                          lw=1.4, label=name)
            summary[p][k] = rec.round(4).tolist()
            dense = space < 10
            tag = {"hog": "Hog", "yolo": "Yolo"}[k]
            mid = (space >= 20) & (space < 80)
            macros += [rf"\newcommand{{\Rec{tag}Dense{p}}}{{{100 * hit[dense].mean():.0f}\%}}",
                       rf"\newcommand{{\Rec{tag}Mid{p}}}{{{100 * hit[mid].mean():.0f}\%}}"]
        macros.append(rf"\newcommand{{\DenseShare{p}}}{{{100 * (space < 10).mean():.0f}\%}}")
        ax[0, j].set(title=f"({'ab'[j]}) Part {p}", ylim=(0, 100), ylabel="召回率（%）" if j == 0 else None)
        ax[0, j].grid(axis="y")
        ax[1, j].bar(np.arange(len(LABELS)), n / n.sum() * 100, 0.7, color=EDGE)
        ax[1, j].set(xlabel="人头间距（像素，最近 3 个标注点的平均距离）", ylabel="占比（%）" if j == 0 else None)
        ax[1, j].set_xticks(np.arange(len(LABELS) - 1) + 0.5, [f"{e:.0f}" for e in EDGES[1:-1]])
        for i in range(len(LABELS)):
            if n[i]:
                ax[1, j].text(i, n[i] / n.sum() * 100, f"{n[i]}", ha="center", va="bottom", fontsize=7.5,
                              color=INK2)
        ax[1, j].set_ylim(0, n.max() / n.sum() * 100 * 1.35)
    ax[0, 0].legend(loc="upper left")
    save(fig, "recall_spacing")
    (ROOT / "paper" / "recall.tex").write_text("% 由 src/fig_recall.py 生成\n" + "\n".join(macros) + "\n")
    print(json.dumps(summary, ensure_ascii=False)); print("\n".join(macros))


if __name__ == "__main__":
    main()
