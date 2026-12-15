"""T3：手工特征 + 岭回归 / SVR 的分块计数回归，不做检测。

每幅图切成 P x P 的块（右、下边缘的块较小），对每块提取前景、边缘、纹理、颜色与位置特征，
回归该块的人数，即真值密度图在块内的积分。目标按块面积换算成“每个完整块的人数”，预测时再乘回面积比，
整图人数为各块预测之和（负值截为 0）。
特征组、块大小和超参数只在 train+val 上按图分组的 5 折交叉验证选择；测试集只评价一次。

python src/feature_regression.py dev    # 特征提取、特征组消融与选参，写 results/featreg/dev.json
python src/feature_regression.py test   # 用 dev 选出的配置在全部 train+val 上训练，评价测试集
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from dataset import DENSITY, ROOT, image_path, load_points, load_split
from preprocess import foreground_mask

OUT, CACHE = ROOT / "results" / "featreg", ROOT / "data" / "cache" / "featreg"
KIND = {"A": "adaptive", "B": "fixed"}
SIZES = (64, 128, 192, 256, 384, 512)  # 最优块大小曾两次落在网格上限，故向上扩展
SVR_SIZES = (128, 192, 256, 384, 512)  # SVR 计算量大，不试最小的块
WORKERS = 4  # 与 GPU 训练进程共用 CPU
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
GROUPS = {  # 特征组：名称 -> 列名前缀
    "前景": ("fg_",),
    "边缘": ("edge_", "ori_", "grad_"),
    "纹理": ("lbp8_", "lbp16_", "glcm_"),
    "颜色与位置": ("gray_", "sat_", "green_", "pos_"),
}
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
SVR_GRID = [dict(C=c, gamma=g, epsilon=e) for c in (10.0, 100.0, 1000.0) for g in (0.0003, 0.001, 0.003, 0.01, 0.03) for e in (0.1,)]
SVR_MAX = 8000  # SVR 训练块数上限（随机抽取），核方法的时间随样本数平方增长


def names():
    n = ["fg_area", "fg_perim", "edge_canny", "edge_canny_fg"]
    n += [f"ori_{k}" for k in range(6)] + ["grad_mean", "grad_std", "grad_fg"]
    n += [f"lbp8_{k}" for k in range(10)] + [f"lbp16_{k}" for k in range(18)]
    n += [f"glcm_{p}_d{d}" for d in (1, 3) for p in GLCM_PROPS]
    n += ["gray_mean", "gray_std", "sat_mean", "green_frac", "pos_y"]
    return n


def image_features(job):
    """返回 (特征 (n_patch, F), 块人数 (n_patch,), 面积比 (n_patch,))。"""
    part, folder, stem, P = job
    img = cv2.imread(str(image_path(part, folder, stem)))
    den = np.load(DENSITY / f"{part}_{KIND[part]}" / folder / f"{stem}.npy")
    H, W = den.shape
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fg = foreground_mask(img).astype(bool)
    perim = fg & ~cv2.erode(fg.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    canny = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0.8), 50, 150) > 0
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    ori = ((np.degrees(np.arctan2(gy, gx)) % 180) // 30).astype(int)  # 6 个无符号方向
    lbp8 = local_binary_pattern(gray, 8, 1, "uniform").astype(int)
    lbp16 = local_binary_pattern(gray, 16, 2, "uniform").astype(int)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] > 40) & (hsv[..., 2] > 40)
    q = (gray // 8).astype(np.uint8)  # GLCM 用 32 级灰度
    feats, counts, areas = [], [], []
    for y in range(0, H, P):
        for x in range(0, W, P):
            s = np.s_[y:y + P, x:x + P]
            a = fg[s].size
            e = canny[s]
            f = [fg[s].mean(), perim[s].sum() / a, e.mean(), (e & fg[s]).sum() / a]
            f += list(np.bincount(ori[s][e], minlength=6) / a)
            f += [mag[s].mean(), mag[s].std(), (mag[s] * fg[s]).sum() / a]
            f += list(np.bincount(lbp8[s].ravel(), minlength=10) / a)
            f += list(np.bincount(lbp16[s].ravel(), minlength=18) / a)
            g = graycomatrix(q[s], [1, 3], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], 32, symmetric=True, normed=True)
            for d in range(2):
                f += [np.nan_to_num(graycoprops(g[:, :, d:d + 1], p).mean(), nan=1.0) for p in GLCM_PROPS]
            f += [gray[s].mean() / 255, gray[s].std() / 255, hsv[s][..., 1].mean() / 255, green[s].mean(),
                  (y + min(P, H - y) / 2) / H]
            feats.append(f)
            counts.append(den[s].sum())
            areas.append(a / P ** 2)
    return np.array(feats, np.float32), np.array(counts), np.array(areas)


def features(part, split, P):
    f = CACHE / f"{part}_{split}_{P}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return [tuple(z[k][z["img"] == i] for k in ("X", "y", "area")) for i in range(z["n"])]
    items = load_split(part, split)
    with ProcessPoolExecutor(WORKERS) as ex:
        out = list(ex.map(image_features, [(part, *it, P) for it in items], chunksize=4))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, X=np.concatenate([o[0] for o in out]), y=np.concatenate([o[1] for o in out]),
             area=np.concatenate([o[2] for o in out]), img=np.repeat(np.arange(len(out)), [len(o[1]) for o in out]),
             n=len(out))
    return out


def columns(group_names):
    pre = tuple(p for g in group_names for p in GROUPS[g])
    return np.array([n.startswith(pre) for n in names()])


def model(kind, hp):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=hp["alpha"]))
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", **hp))


def fit_predict(kind, hp, tr, te, cols, seed=0):
    """tr、te 为每幅图的 (X, y, area) 列表；返回 te 每幅图的预测人数。"""
    X = np.concatenate([t[0] for t in tr])[:, cols]
    y = np.concatenate([t[1] / t[2] for t in tr])  # 每个完整块的人数
    w = np.concatenate([t[2] for t in tr])
    if kind == "svr" and len(y) > SVR_MAX:
        i = np.random.default_rng(seed).choice(len(y), SVR_MAX, replace=False)
        X, y, w = X[i], y[i], w[i]
    sy = y.std()  # 目标标准化，使 SVR 的 C、epsilon 与人数量级无关；岭回归的解不受影响
    m = model(kind, hp)
    m.fit(X, y / sy, **{f"{m.steps[-1][0]}__sample_weight": w})
    return np.array([np.clip(m.predict(t[0][:, cols]) * sy, 0, None) @ t[2] for t in te])


def cv_mae(kind, hp, data, gt, cols, k=5):
    pred = np.zeros(len(data))
    for f, (a, b) in enumerate(GroupKFold(k).split(np.zeros(len(data)), groups=np.arange(len(data)))):
        pred[b] = fit_predict(kind, hp, [data[i] for i in a], [data[i] for i in b], cols, seed=f)
    return float(np.abs(pred - gt).mean()), pred


def official_counts(part, split):
    return np.array([len(load_points(part, *it)) for it in load_split(part, split)], float)


def ridge_best(data, gt, cols):
    return min(({"alpha": a, "MAE": cv_mae("ridge", {"alpha": a}, data, gt, cols)[0]} for a in ALPHAS),
               key=lambda r: r["MAE"])


def dev():
    """岭回归与 SVR 各自选块大小和超参数；特征组消融用岭回归，在其选中的块大小上进行。"""
    res = {}
    for part in "AB":
        gt = np.concatenate([official_counts(part, s) for s in ("train", "val")])
        res[part] = {"ridge_by_size": {}, "svr_by_size": {}, "ablation": []}
        cols = columns(GROUPS)
        for P in SIZES:
            data = features(part, "train", P) + features(part, "val", P)
            r = ridge_best(data, gt, cols)
            res[part]["ridge_by_size"][P] = r
            print(part, f"P={P} ridge", r, flush=True)
            if P in SVR_SIZES:
                grid = [{**hp, "MAE": cv_mae("svr", hp, data, gt, cols)[0]} for hp in SVR_GRID]
                res[part]["svr_by_size"][P] = min(grid, key=lambda r: r["MAE"])
                print(part, f"P={P} svr", res[part]["svr_by_size"][P], flush=True)
        pr = min(res[part]["ridge_by_size"], key=lambda P: res[part]["ridge_by_size"][P]["MAE"])
        ps = min(res[part]["svr_by_size"], key=lambda P: res[part]["svr_by_size"][P]["MAE"])
        res[part]["ridge"] = {"P": pr, **res[part]["ridge_by_size"][pr]}
        res[part]["svr"] = {"P": ps, **res[part]["svr_by_size"][ps]}
        data = features(part, "train", pr) + features(part, "val", pr)
        groups = list(GROUPS)
        for k in range(1, len(groups)):  # 依次加入特征组（全部特征即上面的结果）
            r = ridge_best(data, gt, columns(groups[:k]))
            res[part]["ablation"].append({"groups": groups[:k], **r})
            print(part, f"P={pr} ridge", "+".join(groups[:k]), r, flush=True)
        res[part]["ablation"].append({"groups": groups, **res[part]["ridge_by_size"][pr]})
        for g in groups:  # 去掉某一组
            r = ridge_best(data, gt, columns([x for x in groups if x != g]))
            res[part]["ablation"].append({"groups": [x for x in groups if x != g], "without": g, **r})
            print(part, f"P={pr} ridge 去掉", g, r, flush=True)
        res[part]["constant_MAE"] = float(np.abs(gt - gt.mean()).mean())
        print(part, "选中", res[part]["ridge"], res[part]["svr"], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dev.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))


def test():
    cfg = json.loads((OUT / "dev.json").read_text())
    res = {}
    for part in "AB":
        gt = official_counts(part, "test")
        stems = [s for _, s in load_split(part, "test")]
        cols = columns(GROUPS)
        res[part] = {}
        for kind, keys in (("ridge", ("alpha",)), ("svr", ("C", "gamma", "epsilon"))):
            c = cfg[part][kind]
            P, hp = c["P"], {x: c[x] for x in keys}
            tr = features(part, "train", P) + features(part, "val", P)
            pred = fit_predict(kind, hp, tr, features(part, "test", P), cols)
            e = pred - gt
            res[part][kind] = dict(P=P, hp=hp, MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), bias=e.mean(),
                                   NAE=(np.abs(e) / gt).mean(),
                                   per_image=[dict(stem=s, gt=int(g), pred=float(p)) for s, g, p in zip(stems, gt, pred)])
            print(part, kind, hp, {k: round(float(v), 2) for k, v in res[part][kind].items() if k in ("MAE", "RMSE", "bias")})
    (OUT / "test.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    {"dev": dev, "test": test}[sys.argv[1]]()
