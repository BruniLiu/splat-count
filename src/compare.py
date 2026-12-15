"""汇总各方法的测试结果，输出对比表 results/comparison.json 与论文图。python src/compare.py

需先有 hog/test.json 与 CSRNet 的 eval_*_test.json；若有 yolo/test.json，则 YOLOv8 一并加入表和图。
检测方法作图取按开发集 MAE 选出的配置，即其计数最好的情形；表中同时列出按 F1 选出的配置。
定性图的样例按测试集人数分位数选取，不人工挑选。
"""
import csv
import json

import numpy as np

import hog_baseline as H
from dataset import DENSITY, ROOT, image_path, load_image, load_points
from evaluate import load_model, predict
from fig_traditional import pick
from figstyle import (BLUE, EDGE, INK, METHODS, ORANGE, TEXT_W, box_legend, boxes, head, image_grid, plt,
                      points, save, show, show_density, tag)

RES = ROOT / "results"


def boot(x, n=5000):
    rng = np.random.default_rng(0)
    return np.percentile(x[rng.integers(0, len(x), (n, len(x)))].mean(1), [2.5, 97.5])


def read_log(run):
    rows = list(csv.DictReader(open(RES / run / "log.csv")))
    ep = np.array([int(r["epoch"]) for r in rows])
    v = [(int(r["epoch"]), float(r["val_mae"])) for r in rows if r["val_mae"]]
    return ep, np.array([float(r["train_loss"]) for r in rows]), np.array(v)


def fig_curves(chosen):
    fig, ax = plt.subplots(2, 2, figsize=(TEXT_W, 3.9), sharex=True, layout="constrained")
    for j, p in enumerate("AB"):
        for lr, c in (("1e-5", BLUE), ("3e-5", ORANGE)):
            run = f"csrnet_{p}_lr{lr}"
            ep, loss, v = read_log(run)
            lab = f"${lr[0]}\\times10^{{-5}}$"
            ax[0, j].plot(ep, loss, color=c, lw=0.9, label=lab)
            ax[1, j].plot(v[:, 0], v[:, 1], color=c, lw=0.9)
            if run == chosen[p]:
                k = v[:, 1].argmin()
                ax[1, j].plot(*v[k], "o", ms=6, color=c, mec="white", mew=1.2, zorder=5)
                ax[1, j].annotate(f"选中：第 {v[k, 0]:.0f} 轮，验证 MAE {v[k, 1]:.1f}", v[k], (0.97, 0.95),
                                  textcoords="axes fraction", ha="right", va="top", fontsize=9, color=INK,
                                  arrowprops=dict(arrowstyle="-", color=EDGE, lw=0.6))
        ax[0, j].set(title=f"({'ab'[j]}) Part {p}：训练损失", yscale="log")
        ax[1, j].set(title=f"({'cd'[j]}) Part {p}：验证集 MAE", yscale="log", xlabel="训练轮数")
        for i in (0, 1):
            ax[i, j].grid(axis="y", which="major")
    ax[0, 0].legend(loc="upper right", title="学习率", title_fontsize=9)
    save(fig, "training_curves")


def fig_quant(D):
    """上：逐图预测与标注（对数坐标）；下：按人数四分位分组的平均相对误差。"""
    ms = [k for k in ("hog", "yolo", "csr") if k in D["A"]]
    fig = plt.figure(figsize=(TEXT_W, 5.9), layout="constrained")
    ax = fig.subplots(2, 2, height_ratios=[1.3, 1])
    out = {}
    for j, p in enumerate("AB"):
        d, a = D[p], ax[0, j]
        lo, hi = max(d["gt"].min() * 0.6, 1), max(d["gt"].max(), *(d[k].max() for k in ms)) * 1.4
        a.plot([lo, hi], [lo, hi], color=EDGE, lw=0.8, zorder=1)
        a.text(hi / 1.6, hi / 1.6 / 1.5, "$y=x$", ha="left", va="top", fontsize=9, color="#666666")
        for k in ms:
            name, c = METHODS[k]
            a.scatter(d["gt"], np.maximum(d[k], lo), s=10, color=c, alpha=0.85, edgecolors="white",
                      linewidths=0.3, zorder=3 if k == "csr" else 2,
                      label=f"{name}（MAE {np.abs(d[k] - d['gt']).mean():.1f}）")
        a.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel="标注人数", ylabel="预测人数",
              title=f"({'ab'[j]}) Part {p}：逐图预测")
        a.set_aspect("equal")
        a.grid(lw=0.5); a.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.2)
        b = ax[1, j]
        q = np.array_split(np.argsort(d["gt"], kind="stable"), 4)
        out[p] = {"range": [f"{d['gt'][i].min():.0f}–{d['gt'][i].max():.0f}" for i in q]}
        w = 0.82 / len(ms)
        for t, k in enumerate(ms):
            m = [100 * (np.abs(d[k][i] - d["gt"][i]) / d["gt"][i]).mean() for i in q]
            out[p][k] = m
            bars = b.bar(np.arange(4) + (t - (len(ms) - 1) / 2) * w, m, w * 0.9, color=METHODS[k][1],
                         label=METHODS[k][0])
            b.bar_label(bars, fmt="%.0f", fontsize=8, padding=1.5, color=INK)
        b.set_xticks(range(4), out[p]["range"])
        b.set(title=f"({'cd'[j]}) Part {p}：分组相对误差", xlabel="标注人数（按四分位分组）",
              ylabel="平均相对误差（%）")
        b.set_ylim(0, b.get_ylim()[1] * 1.08)
        b.grid(axis="y"); b.tick_params(axis="x", length=0)
    ax[1, 0].legend(loc="upper right")
    save(fig, "quantitative")
    return out


def yolo_cfg():
    f = RES / "yolo" / "test.json"
    return json.loads(f.read_text()) if f.exists() else None


def yolo_boxes(p, folder, stem, cfg):
    """按 YOLOv8 选定配置（by_MAE）从检测缓存取框；导入 yolo_baseline 会改写 H 的阈值网格，取完即恢复。"""
    saved = H.THRESHOLDS, H.NMS_IOUS
    import yolo_baseline as Y
    H.THRESHOLDS, H.NMS_IOUS = saved
    items, dets = Y.detections(p, "test", cfg["size"])
    d = H.nms(dets[items.index((folder, stem))], cfg["nms"])
    d = d[d[:, 4] >= cfg["thr"] - 1e-6]
    return d, Y.match_flags(d, load_points(p, folder, stem))


def fig_qualitative(D, chosen):
    """Part B、Part A 各按人数 10%/50%/90% 分位取 3 幅测试图；列为标注、各方法检测框、真值与预测密度图。"""
    yc = yolo_cfg()
    rows = [(p, *pick(p, "test", q)) for p in "BA" for q in (0.1, 0.5, 0.9)]
    names = ["图像与标注", "HOG+SVM"] + (["YOLOv8"] if yc else []) + ["真值密度图", "CSRNet 预测"]
    cols = [f"({c}) {n}" for c, n in zip("abcde", names)]
    hog_fin = {p: json.loads((RES / "hog" / "dev.json").read_text())[p]["final"] for p in "AB"}
    imgs = [load_image(image_path(p, f, s)) for p, f, s in rows]
    fig, ax = image_grid([im.shape[0] / im.shape[1] for im in imgs], len(cols), top=0.21, bottom=0.27)
    for a, t in zip(ax[0], cols):
        head(a, t)
    models = {p: load_model(chosen[p])[0] for p in "AB"}
    for row, (p, folder, stem), img in zip(ax, rows, imgs):
        i = D[p]["stem"].index(stem)
        pts, h, w = load_points(p, folder, stem), *img.shape[:2]
        show(row[0], img); points(row[0], pts, s=0.8 if len(pts) > 300 else 1.5)
        tag(row[0], f"Part {p}：{len(pts)} 人", fs=8)
        dets = [("hog", *H.final_boxes(p, folder, stem, hog_fin[p]))]
        if yc:
            dets.append(("yolo", *yolo_boxes(p, folder, stem, yc[p]["by_MAE"])))
        for a, (k, d, tp) in zip(row[1:], dets):
            assert len(d) == D[p][k][i], (k, stem, len(d), D[p][k][i])
            show(a, img); boxes(a, d, tp, lw=0.4)
            tag(a, f"{len(d)}（匹配 {tp.sum()}）", fs=8)
        den = np.load(DENSITY / f"{p}_{'adaptive' if p == 'A' else 'fixed'}" / folder / f"{stem}.npy")
        pred = predict(models[p], img).cpu().numpy()
        vmax = np.percentile(den, 99.5)
        show_density(row[-2], den, h, w, vmax); tag(row[-2], f"{den.sum(dtype=np.float64):.0f}", fs=8)
        show_density(row[-1], pred / 64, pred.shape[0] * 8, pred.shape[1] * 8, vmax)
        row[-1].set_xlim(0, w); row[-1].set_ylim(h, 0)
        tag(row[-1], f"{pred.sum():.0f}", fs=8)
        assert abs(pred.sum() - D[p]["csr"][i]) < 0.5, (stem, pred.sum(), D[p]["csr"][i])
    box_legend(fig)
    save(fig, "qualitative")


def main():
    dev, test = (json.loads((RES / "hog" / f"{n}.json").read_text()) for n in ("dev", "test"))
    chosen = json.loads((RES / "csrnet_selected.json").read_text())
    yolo, D, table = yolo_cfg(), {}, {}
    for p in "AB":
        ev = json.loads((RES / chosen[p] / f"eval_{p}_test.json").read_text())
        hg = test[p]["by_MAE"]["per_image"]
        assert [r["stem"] for r in ev["per_image"]] == [r["stem"] for r in hg]
        D[p] = dict(stem=[r["stem"] for r in hg], gt=np.array([r["gt"] for r in hg], float),
                    hog=np.array([r["pred"] for r in hg], float),
                    csr=np.array([r["pred"] for r in ev["per_image"]], float))
        assert (D[p]["gt"] == [r["gt"] for r in ev["per_image"]]).all()
        f1 = np.array([r["pred"] for r in test[p]["by_F1"]["per_image"]], float)
        gt, rows = D[p]["gt"], {}
        runs = [("HOG+SVM (dev F1)", f1), ("HOG+SVM (dev MAE)", D[p]["hog"])]
        if yolo:
            yf, ym = ([r["pred"] for r in yolo[p][k]["per_image"]] for k in ("by_F1", "by_MAE"))
            assert [r["stem"] for r in yolo[p]["by_MAE"]["per_image"]] == D[p]["stem"]
            D[p]["yolo"] = np.array(ym, float)
            runs += [("YOLOv8 (dev F1)", np.array(yf, float)), ("YOLOv8 (dev MAE)", D[p]["yolo"])]
        for n, x in runs + [("CSRNet", D[p]["csr"])]:
            e = x - gt
            rows[n] = dict(MAE=np.abs(e).mean(), CI=boot(np.abs(e)).tolist(),
                           RMSE=np.sqrt((e ** 2).mean()), bias=e.mean(), NAE=(np.abs(e) / gt).mean())
            print(f"{p} {n:18s}", {k: np.round(v, 3).tolist() for k, v in rows[n].items()})
        diff = np.abs(D[p]["csr"] - gt) - np.abs(D[p]["hog"] - gt)
        rows["CSRNet - HOG(dev MAE)"] = dict(dMAE=diff.mean(), CI=boot(diff).tolist())
        print(f"{p} 差值", rows["CSRNet - HOG(dev MAE)"], "恒定预测 MAE", test[p]["predict_dev_mean_MAE"],
              "PSNR", ev["PSNR"], "SSIM", ev["SSIM"])
        table[p] = {**rows, "constant_MAE": test[p]["predict_dev_mean_MAE"],
                    "PSNR": ev["PSNR"], "SSIM": ev["SSIM"], "csrnet_run": chosen[p]}
    fig_curves(chosen)
    table["relative_error_by_quartile"] = fig_quant(D)
    print(json.dumps(table["relative_error_by_quartile"], ensure_ascii=False))
    (RES / "comparison.json").write_text(json.dumps(table, indent=1, default=float, ensure_ascii=False))
    fig_qualitative(D, chosen)


if __name__ == "__main__":
    main()
