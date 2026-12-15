"""YOLOv8x（COCO 预训练，person 类）计数对比。协议与 hog_baseline.py 一致。

在 venv_yolo 中运行（见 setup_yolo.sh）：
  python src/yolo_baseline.py calib   # 用 Part B 开发集高分框估计头部相对位置
  python src/yolo_baseline.py dev     # 分辨率、置信度、NMS 只在 train+val 上选
  python src/yolo_baseline.py test    # 用 dev 选出的配置评价测试集
"""
import json
import os
import sys

from dataset import ROOT

os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "weights" / "ultralytics_cfg"))

import numpy as np

import hog_baseline as H
from dataset import image_path, load_points
from PIL import Image

OUT, CACHE = ROOT / "results" / "yolo", ROOT / "data" / "cache" / "yolo"
# Part A 在 3200 处仍在改善，故向上扩展；Part B 在 2560 处已到最优
SIZES = {"A": (640, 1280, 1920, 2560, 3200, 3840, 4480), "B": (640, 1280, 1920, 2560, 3200)}
FLOOR = 0.001  # 与 Ultralytics 评估时的默认置信度下限一致
H.THRESHOLDS = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
# 低置信度下最优 NMS 落在 0.3（原网格下限），故向下扩展
H.NMS_IOUS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
# YOLO 框紧贴可见身体，遮挡时只剩头肩，因此头部位置按框宽而不是框高定义
HEAD_W = 0.26  # 头部中心到框顶的距离 / 框宽：calib 中 4486 个高分框的中位数 0.256
# HOG 的匹配半径为窗口宽的 0.25，相当于人高的 1/6；全身紧框宽约为人高的 0.4，对应 0.4 倍框宽
TOL_W = 0.40
_model = None


def show(tag, r):
    H.show(f"{tag} thr={r['thr']:.3f}", r)


def detect(part, folder, stem, size):
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(str(ROOT / "weights" / "yolov8x.pt"))
    r = _model.predict(str(image_path(part, folder, stem)), imgsz=size, conf=FLOOR, iou=0.7, classes=[0],
                       max_det=10000, half=True, verbose=False)[0].boxes
    b = r.xyxy.float().cpu().numpy()
    return np.column_stack([b[:, :2], b[:, 2:] - b[:, :2], r.conf.float().cpu().numpy()]).astype(np.float32)


def detections(part, split, size):
    items = H.items_of(part, split)
    f = CACHE / f"{part}_{split}_{size}_c{FLOOR}.npz"
    if f.exists():
        z = np.load(f)
        return items, np.split(z["d"], np.cumsum(z["n"])[:-1])
    d = [detect(part, *i, size) for i in items]
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, d=np.concatenate(d), n=[len(x) for x in d])
    return items, d


def match_flags(d, pts):
    tp, used = np.zeros(len(d), bool), np.zeros(len(pts), bool)
    for i, (x, y, w, h) in enumerate(d[:, :4]):
        dist = np.hypot(pts[:, 0] - (x + w / 2), pts[:, 1] - (y + min(HEAD_W * w, h / 2)))
        dist[used] = np.inf
        j = int(dist.argmin())
        if dist[j] <= TOL_W * w:
            tp[i] = used[j] = True
    return tp


def curve(d, pts, width):
    mirror = np.column_stack([width - pts[:, 0], pts[:, 1]])
    out = np.zeros((len(H.NMS_IOUS), len(H.THRESHOLDS), 3), int)
    for a, iou in enumerate(H.NMS_IOUS):
        k = H.nms(d, iou)
        tp, ctl = match_flags(k, pts), match_flags(k, mirror)
        for b, t in enumerate(H.THRESHOLDS):
            m = k[:, 4] >= t - 1e-6
            out[a, b] = m.sum(), tp[m].sum(), ctl[m].sum()
    return out


def run(part, split, size):
    items, dets = detections(part, split, size)
    pts = [load_points(part, *i) for i in items]
    ws = [Image.open(image_path(part, *i)).size[0] for i in items]
    return np.array([curve(d, p, w) for d, p, w in zip(dets, pts, ws)]), np.array([len(p) for p in pts])


def calib():
    items, dets = detections("B", "dev", 1920)
    rel = []
    for i, d in zip(items, dets):
        p = load_points("B", *i)
        for x, y, w, h, s in H.nms(d, 0.5):
            if s < 0.8:
                continue
            q = np.column_stack([(p[:, 0] - x) / w, (p[:, 1] - y) / w, (p[:, 1] - y) / h])
            q = q[(np.abs(q[:, 0] - 0.5) < 0.4) & (q[:, 1] > -0.1) & (q[:, 2] < 0.5)]
            if len(q):
                rel.append([*q[q[:, 1].argmin()], h / w])
    rel = np.array(rel)
    print(f"高分框 {len(rel)}；头部 x/w、y/w、y/h、框 h/w 的 25/50/75 分位：")
    print(np.percentile(rel, [25, 50, 75], axis=0).round(3))


def dev():
    res = {}
    for part in "AB":
        R, C = {"sizes": {}}, {}
        for s in SIZES[part]:
            C[s], gt = run(part, "dev", s)
            R["sizes"][s] = {f"by_{k}": H.evaluate(C[s], gt, k)[0] for k in ("F1", "MAE")}
            for k in ("F1", "MAE"):
                show(f"{part} imgsz={s} by_{k}", R["sizes"][s][f"by_{k}"])
        for k, best in (("F1", max), ("MAE", min)):
            s = best(SIZES[part], key=lambda s: R["sizes"][s][f"by_{k}"][k])
            R[f"by_{k}"] = {"size": s, **R["sizes"][s][f"by_{k}"]}
            show(f"{part} FINAL by_{k} imgsz={s}", R[f"by_{k}"])
        res[part] = R
    (OUT / "dev.json").write_text(json.dumps(res, indent=1))


def test():
    cfg, res = json.loads((OUT / "dev.json").read_text()), {}
    for part in "AB":
        res[part] = {}
        for k in ("by_F1", "by_MAE"):
            c = cfg[part][k]
            cur, gt = run(part, "test", c["size"])
            x = cur[:, H.NMS_IOUS.index(c["nms"]), list(H.THRESHOLDS).index(c["thr"])]
            r = dict(size=c["size"], nms=c["nms"], thr=c["thr"], **H.metrics(x, gt))
            show(f"{part} test {k} imgsz={c['size']}", r)
            r["per_image"] = [dict(stem=i[1], gt=int(g), pred=int(n), tp=int(t))
                              for i, g, (n, t, _) in zip(H.items_of(part, "test"), gt, x)]
            res[part][k] = r
    (OUT / "test.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"calib": calib, "dev": dev, "test": test}[sys.argv[1]]()
