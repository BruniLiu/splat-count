"""T1：OpenCV 预训练 HOG + 线性 SVM 行人检测计数。

流程：预处理 -> 放大 -> 多尺度滑窗 HOG+SVM -> 分数阈值 -> NMS -> 框数即人数。
用法：python src/hog_baseline.py dev   # 调参与消融，只用 train+val
      python src/hog_baseline.py test  # 读取 dev 选出的配置，测试集评价
"""
import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image

from dataset import ROOT, image_path, load_points, load_split
from preprocess import PREPROCESS, add_noise, foreground_mask

OUT = ROOT / "results" / "hog"
CACHE = ROOT / "data" / "cache" / "hog"
FLOOR = -1.0  # 缓存的最低 SVM 分数
THRESHOLDS = np.round(np.arange(-1.0, 1.61, 0.1), 2)
NMS_IOUS = (0.3, 0.4, 0.5, 0.6, 0.7)
HEAD_Y = 0.17     # 头部中心在框高的比例：Part B 训练/验证图高分框实测中位数 0.167
MATCH_TOL = 0.25  # 匹配半径 = 0.25 x 框宽，约一个头宽
MASK_COVER = 0.5
UPS = (1, 2, 3, 4)
WORKERS = 8  # 容器 CPU 配额约 6.8 核，再多会互相抢占
BASE = dict(pre="none", noise="clean", up=1, stride=8, step=1.05)


def detect(job):
    """返回 (N,6)：x, y, w, h, score, 前景覆盖率，坐标在原图尺度。"""
    part, folder, stem, c = job
    cv2.setNumThreads(1)
    img = cv2.imread(str(image_path(part, folder, stem)), cv2.IMREAD_COLOR)
    img = add_noise(img, c["noise"], zlib.crc32(f"{part}{folder}{stem}".encode()))
    img = PREPROCESS[c["pre"]](img)
    integral = cv2.integral(foreground_mask(img))
    big = img if c["up"] == 1 else cv2.resize(img, None, fx=c["up"], fy=c["up"],
                                              interpolation=cv2.INTER_CUBIC)
    # 窗口为 64x128，过小的图补边，保证至少能放一个窗口
    ph, pw = max(128 - big.shape[0], 0), max(64 - big.shape[1], 0)
    if ph or pw:
        big = cv2.copyMakeBorder(big, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    b, s = hog.detectMultiScale(big, hitThreshold=FLOOR, winStride=(c["stride"],) * 2,
                                padding=(16, 16), scale=c["step"], groupThreshold=0)
    if len(b) == 0:
        return np.zeros((0, 6), np.float32)
    b = np.asarray(b, np.float64) / c["up"]
    H, W = img.shape[:2]
    x0, y0 = np.clip(b[:, 0], 0, W).astype(int), np.clip(b[:, 1], 0, H).astype(int)
    x1 = np.clip(b[:, 0] + b[:, 2], 0, W).astype(int)
    y1 = np.clip(b[:, 1] + b[:, 3], 0, H).astype(int)
    area = np.maximum((x1 - x0) * (y1 - y0), 1)
    cover = (integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]) / area
    return np.column_stack([b, np.ravel(s), cover]).astype(np.float32)


def nms(d, iou):
    d = d[np.argsort(-d[:, 4], kind="stable")]
    x1, y1, x2, y2 = d[:, 0], d[:, 1], d[:, 0] + d[:, 2], d[:, 1] + d[:, 3]
    area, alive, keep = d[:, 2] * d[:, 3], np.ones(len(d), bool), []
    for i in range(len(d)):
        if not alive[i]:
            continue
        keep.append(i)
        w = np.minimum(x2[i], x2[i + 1:]) - np.maximum(x1[i], x1[i + 1:])
        h = np.minimum(y2[i], y2[i + 1:]) - np.maximum(y1[i], y1[i + 1:])
        inter = np.maximum(w, 0) * np.maximum(h, 0)
        alive[i + 1:] &= inter / (area[i] + area[i + 1:] - inter) <= iou
    return d[keep]


def match_flags(d, pts):
    """按分数从高到低，把预测头部位置与最近的未匹配标注点一对一匹配，返回逐框 TP 标记。"""
    tp, used = np.zeros(len(d), bool), np.zeros(len(pts), bool)
    for i, (x, y, w, h) in enumerate(d[:, :4]):
        dist = np.hypot(pts[:, 0] - (x + w / 2), pts[:, 1] - (y + HEAD_Y * h))
        dist[used] = np.inf
        j = int(dist.argmin())
        if dist[j] <= MATCH_TOL * w:
            tp[i] = used[j] = True
    return tp


def final_boxes(part, folder, stem, fin, by="by_MAE", masked=None):
    """按 dev 选出的最终配置 fin 给出保留的框 (N,6) 与逐框匹配标记；masked 可覆盖是否做前景筛选（作图对比用）。"""
    c = {**BASE, **{k: v for k, v in fin["config"].items() if k != "masked"}}
    d = detect((part, folder, stem, c))
    if fin["config"].get("masked") if masked is None else masked:
        d = d[d[:, 5] >= MASK_COVER]
    d = nms(d, fin[by]["nms"])
    d = d[d[:, 4] >= fin[by]["thr"] - 1e-6]
    return d, match_flags(d, load_points(part, folder, stem))


def curve(job):
    """单张图：对每个 (NMS, 阈值) 给出 [检测数, TP, 对照 TP]。

    对照 TP：把标注点水平镜像后再匹配，估计相同人群密度下靠碰运气能匹配多少。
    贪心 NMS 与匹配都按分数降序进行，低分框不影响高分框，因此一次计算即可覆盖全部阈值。
    """
    d, pts, width, masked = job
    mirror = np.column_stack([width - pts[:, 0], pts[:, 1]])
    if masked:
        d = d[d[:, 5] >= MASK_COVER]
    out = np.zeros((len(NMS_IOUS), len(THRESHOLDS), 3), int)
    for a, iou in enumerate(NMS_IOUS):
        k = nms(d, iou)
        tp, ctl = match_flags(k, pts), match_flags(k, mirror)
        for b, t in enumerate(THRESHOLDS):
            m = k[:, 4] >= t - 1e-6
            out[a, b] = m.sum(), tp[m].sum(), ctl[m].sum()
    return out


def items_of(part, split):
    return load_split(part, "train") + load_split(part, "val") if split == "dev" else load_split(part, split)


def run(ex, part, split, masked=False, **kw):
    """返回 (图, NMS, 阈值, [检测数, TP, 对照 TP]) 数组与真实人数；检测结果落盘缓存。"""
    c = {**BASE, **kw}
    items = items_of(part, split)
    f = CACHE / f"{part}_{split}_{c['pre']}_{c['noise']}_u{c['up']}_s{c['stride']}_m{c['step']}.npz"
    if f.exists():
        z = np.load(f)
        dets = np.split(z["d"], np.cumsum(z["n"])[:-1])
    else:
        dets = list(ex.map(detect, [(part, *i, c) for i in items], chunksize=2))
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, d=np.concatenate(dets), n=[len(d) for d in dets])
    pts = [load_points(part, *i) for i in items]
    widths = [Image.open(image_path(part, *i)).size[0] for i in items]
    cur = np.array(list(ex.map(curve, [(d, p, w, masked) for d, p, w in zip(dets, pts, widths)],
                               chunksize=2)))
    return cur, np.array([len(p) for p in pts])


def metrics(c, gt):
    """c: (图, [检测数, TP, 对照 TP])，gt: 逐图人数。"""
    n, tp = c[:, 0], c[:, 1]
    e, T = n - gt, max(tp.sum(), 1e-9)
    p, r = T / max(n.sum(), 1), T / gt.sum()
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2.0).mean()), bias=e.mean(),
                P=p, R=r, F1=2 * p * r / (p + r),
                F1_chance=2 * c[:, 2].sum() / (n.sum() + gt.sum()))


def select(cur, gt, by):
    best = None
    for a in range(len(NMS_IOUS)):
        for b in range(len(THRESHOLDS)):
            m = metrics(cur[:, a, b], gt)
            key = m["F1"] if by == "F1" else -m["MAE"]
            if best is None or key > best[0]:
                best = key, a, b, m
    return best[1:]


def paired_ci(cur, ref, gt, n_boot=2000):
    """相对参照的 MAE、F1 差值及 95% 逐图配对 bootstrap 区间。cur/ref: (图, 3)。"""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(gt), (n_boot, len(gt)))
    mae = np.abs(cur[:, 0] - gt) - np.abs(ref[:, 0] - gt)
    f1 = lambda c, i: 2 * c[i, 1].sum(-1) / (c[i, 0].sum(-1) + gt[i].sum(-1))
    d = f1(cur, idx) - f1(ref, idx)
    return dict(dMAE=mae.mean(), dMAE_ci=np.percentile(mae[idx].mean(1), [2.5, 97.5]).tolist(),
                dF1_ci=np.percentile(d, [2.5, 97.5]).tolist())


def show(tag, r):
    print(f"{tag:38s} nms={r['nms']} t={r['thr']:+.1f} MAE={r['MAE']:7.2f} RMSE={r['RMSE']:7.2f} "
          f"bias={r['bias']:+8.2f} P={r['P']:.3f} R={r['R']:.3f} F1={r['F1']:.3f} (chance {r['F1_chance']:.3f})"
          + (f" dMAE={r['dMAE']:+.2f} {np.round(r['dMAE_ci'], 2)} dF1_ci={np.round(r['dF1_ci'], 4)}"
             if "dMAE" in r else ""), flush=True)


def evaluate(cur, gt, by="F1"):
    a, b, m = select(cur, gt, by)
    return dict(nms=NMS_IOUS[a], thr=float(THRESHOLDS[b]), **m), cur[:, a, b]


def dev(ex):
    res = {}
    for part in "AB":
        R = res[part] = {"params": {}, "preprocess": {}, "noise": {}}
        # 1) 检测参数：先定放大倍数，再逐项改步长与尺度步进
        for up in UPS:
            R["params"][f"up{up}_s8_m1.05"] = evaluate(*run(ex, part, "dev", up=up))[0]
            show(f"{part} up={up}", R["params"][f"up{up}_s8_m1.05"])
        up = max(UPS, key=lambda u: R["params"][f"up{u}_s8_m1.05"]["F1"])
        best = dict(up=up, stride=8, step=1.05)
        final = dict(best)
        for kw in (dict(stride=4), dict(step=1.1)):
            c = {**best, **kw}
            k = f"up{up}_s{c['stride']}_m{c['step']}"
            R["params"][k] = evaluate(*run(ex, part, "dev", **c))[0]
            show(f"{part} {k}", R["params"][k])
            if R["params"][k]["F1"] > R["params"][f"up{up}_s8_m1.05"]["F1"]:
                final.update(kw)  # 消融统一用步长 8 以控制耗时，最终配置采用更优值
        # 2) 预处理消融：每种预处理各自重新选阈值和 NMS，避免分数偏移造成不公平
        cur0, gt = run(ex, part, "dev", **best)
        r0, ref = evaluate(cur0, gt)
        for name, kw in [(n, dict(pre=n)) for n in PREPROCESS] + [("otsu_mask", dict(masked=True))]:
            r, c = evaluate(*run(ex, part, "dev", **best, **kw))
            r.update(paired_ci(c, ref, gt))
            R["preprocess"][name] = r
            show(f"{part} pre={name}", r)
        # 3) 加噪（仅 val，控制耗时）：固定干净图像上选出的阈值，检验滤波的去噪作用
        a, b = NMS_IOUS.index(r0["nms"]), list(THRESHOLDS).index(r0["thr"])
        for noise in ("clean", "gauss20", "sp5"):
            for pre in ("none", "gaussian3", "gaussian5", "median3", "bilateral"):
                cur, gv = run(ex, part, "val", **best, pre=pre, noise=noise)
                r = dict(nms=r0["nms"], thr=r0["thr"], **metrics(cur[:, a, b], gv))
                R["noise"][f"{noise}/{pre}"] = r
                show(f"{part} {noise} pre={pre}", r)
        # 4) 最终配置：预处理按 F1 选；另记录按 MAE 选阈值的版本，用于说明误差抵消
        name = max(R["preprocess"], key=lambda n: R["preprocess"][n]["F1"])
        kw = dict(masked=True) if name == "otsu_mask" else dict(pre=name)
        cur, gt = run(ex, part, "dev", **final, **kw)
        R["final"] = {"config": {**final, **kw}, "by_F1": evaluate(cur, gt, "F1")[0],
                      "by_MAE": evaluate(cur, gt, "MAE")[0]}
        show(f"{part} FINAL by F1  ({name})", R["final"]["by_F1"])
        show(f"{part} FINAL by MAE ({name})", R["final"]["by_MAE"])
    (OUT / "dev.json").write_text(json.dumps(res, indent=1))


def test(ex):
    cfg, res = json.loads((OUT / "dev.json").read_text()), {}
    for part in "AB":
        fin, res[part] = cfg[part]["final"], {}
        cur, gt = run(ex, part, "test", **fin["config"])
        stems = [s for _, s in items_of(part, "test")]
        for by in ("by_F1", "by_MAE"):
            a, b = NMS_IOUS.index(fin[by]["nms"]), list(THRESHOLDS).index(fin[by]["thr"])
            c = cur[:, a, b]
            r = dict(nms=fin[by]["nms"], thr=fin[by]["thr"], **metrics(c, gt))
            show(f"{part} test {by}", r)
            r["per_image"] = [dict(stem=s, gt=int(g), pred=int(n), tp=int(t))
                              for s, g, (n, t, _) in zip(stems, gt, c)]
            res[part][by] = r
        tr = np.mean([len(load_points(part, *i)) for i in items_of(part, "dev")])
        res[part]["predict_dev_mean_MAE"] = float(np.abs(gt - tr).mean())
        print(f"{part} 参照：恒定预测开发集平均人数 MAE={np.abs(gt - tr).mean():.2f}")
    (OUT / "test.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        {"dev": dev, "test": test}[sys.argv[1]](ex)
