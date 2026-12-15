"""训练 CSRNet 及其高斯基元输出头变体。数据整体驻留显存，裁剪与翻转在 GPU 上完成。

python src/train_csrnet.py --part A --name csrnet_A
python src/train_csrnet.py --part A --name gauss_A --head iso --loss bayes
只使用 train/val；测试集评价见 evaluate.py。
"""
import argparse
import copy
import csv
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from scipy.spatial import cKDTree

from bayes_loss import BG_RATIO, bayes_loss
from dataset import (DENSITY, MEAN, ROOT, STD, STRIDE, image_path, in_bounds, load_image, load_points,
                     load_split, pool_density)
from gauss_head import CHANNELS, CountNet

SCALE = 100.0  # 密度值很小，目标放大 100 倍训练，计数时除回


CELLS = range(5, 13)  # 随机缩放：每个输出单元对应原图 5～12 像素，即放大 1.6 倍到缩小 0.67 倍
LUMA = torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1)


def to_gray(x):
    """把归一化后的图像转为灰度（三通道相同），再按原均值方差归一化。"""
    mean, std = (torch.from_numpy(v).to(x).view(3, 1, 1) for v in (MEAN, STD))
    return ((x * std + mean).mul(LUMA.to(x)).sum(0, keepdim=True) - mean) / std


def head_boxes(p):
    """(N,2) -> (N,3)：附上人头框边长，取到最近 3 个标注点的平均距离并截断到 [4, 128]（Bayesian Loss 原实现）。"""
    if len(p) < 2:
        return np.c_[p, np.full(len(p), 128.0)]
    d, _ = cKDTree(p).query(p, min(4, len(p)))
    return np.c_[p, np.clip(d[:, 1:].mean(1), 4, 128)]


def crop_points(p, x0, y0, size, scale, flip, out):
    """p (N,3) 为原图坐标的点与人头框边长；裁剪区为原图 [x0, x0+size)^2，再缩放 scale 倍、按需水平翻转。

    返回裁剪块坐标下的点 (M,2) 与目标值 (M,)：人头框落在裁剪区内的面积比例。
    与 Bayesian Loss 原实现相同，只保留比例不小于 0.3 的点，边界上的人按比例计入。"""
    o = p.new_tensor([x0, y0])
    lo, hi = p[:, :2] - p[:, 2:] / 2, p[:, :2] + p[:, 2:] / 2
    inter = (torch.minimum(hi, o + size) - torch.maximum(lo, o)).clamp(min=0).prod(1)
    ratio = (inter / p[:, 2] ** 2).clamp(max=1)
    keep = ratio >= 0.3
    q = (p[keep, :2] - o) * scale
    if flip:
        q[:, 0] = out - q[:, 0]
    return q, ratio[keep]


class GPUData:
    def __init__(self, part, split, kind, min_side=0, device="cuda", full=False, points=False):
        self.items = load_split(part, split)
        self.img, self.den, self.count, self.full, self.side, self.pts = [], [], [], [], [], []
        for folder, stem in self.items:
            img = load_image(image_path(part, folder, stem))
            den = np.load(DENSITY / f"{part}_{kind}" / folder / f"{stem}.npy")
            h, w = den.shape
            # 右下补边到 8 的倍数；训练时还要不小于裁剪边长。补边区为均值色，密度为 0
            ph, pw = (max(-(-n // STRIDE) * STRIDE, min_side) for n in (h, w))
            x = np.zeros((ph, pw, 3), np.float32)
            x[:h, :w] = (img.astype(np.float32) / 255 - MEAN) / STD
            den = np.pad(den, ((0, ph - h), (0, pw - w)))
            d = pool_density(den.astype(np.float64))
            if full:  # 随机缩放需要原分辨率密度图
                self.full.append(torch.from_numpy(den)[None].to(device))
            self.side.append(min(h, w))
            self.img.append(torch.from_numpy(x.transpose(2, 0, 1)).half().to(device))
            self.den.append(torch.from_numpy(d.astype(np.float32))[None].to(device))
            pts = load_points(part, folder, stem)
            self.count.append(len(pts))  # 官方人数，含越界点
            if points:  # Bayesian Loss 用图内标注点
                self.pts.append(torch.from_numpy(head_boxes(pts[in_bounds(pts, h, w)])).float().to(device))

    def batch(self, idx, crop, rng):
        """随机裁剪（起点对齐 8 像素，使 1/8 密度图精确对应）+ 水平翻转。

        返回图像、1/8 密度图，以及每幅图的 (点, 目标, 背景距离)；未载入标注点时第三项为 None。"""
        xs, ds, ps, k = [], [], [], crop // STRIDE
        for i in idx:
            x, d = self.img[i], self.den[i]
            r, c = rng.integers(d.shape[1] - k + 1), rng.integers(d.shape[2] - k + 1)
            x = x[:, r * STRIDE:r * STRIDE + crop, c * STRIDE:c * STRIDE + crop]
            d = d[:, r:r + k, c:c + k]
            flip = rng.random() < 0.5
            if flip:
                x, d = x.flip(-1), d.flip(-1)
            xs.append(x), ds.append(d)
            if self.pts:
                ps.append((*crop_points(self.pts[i], c * STRIDE, r * STRIDE, crop, 1.0, flip, crop),
                           BG_RATIO * self.side[i]))
        return torch.stack(xs).float(), torch.stack(ds), ps or None

    def batch_scaled(self, idx, crop, rng):
        """随机缩放裁剪：从原图取边长 k*crop/8 的方块缩放到 crop，密度按 k*k 块求和，人数严格守恒。

        自适应核的 sigma 与人头间距成正比，随图像一起缩放仍然自洽。
        """
        xs, ds, ps, n = [], [], [], crop // STRIDE
        for i in idx:
            x, d = self.img[i], self.full[i]
            ok = [k for k in CELLS if k * n <= max(crop, self.side[i])]  # 小图不取过大方块，避免大片补边
            k = int(rng.choice(ok))
            s = k * n
            r, c = rng.integers(d.shape[1] - s + 1), rng.integers(d.shape[2] - s + 1)
            x, d = x[:, r:r + s, c:c + s].float(), d[:, r:r + s, c:c + s]
            if s != crop:
                x = F.interpolate(x[None], size=(crop, crop), mode="bilinear", antialias=True,
                                  align_corners=False)[0]
            d = d.reshape(1, n, k, n, k).sum((2, 4))
            flip = rng.random() < 0.5
            if flip:
                x, d = x.flip(-1), d.flip(-1)
            xs.append(x), ds.append(d)
            if self.pts:  # 背景距离随图像一起缩放
                ps.append((*crop_points(self.pts[i], c, r, s, crop / s, flip, crop),
                           BG_RATIO * self.side[i] * crop / s))
        return torch.stack(xs), torch.stack(ds), ps or None


@torch.no_grad()
def validate(model, data):
    model.eval()
    err = []
    for x, n in zip(data.img, data.count):
        with torch.autocast("cuda", torch.bfloat16):
            y = model(x[None].float())
        err.append(y.float().sum().item() / SCALE - n)
    model.train()
    err = np.array(err)
    return tuple(round(float(v), 3) for v in (np.abs(err).mean(), np.sqrt((err ** 2).mean()), err.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices="AB", required=True)
    ap.add_argument("--kind", choices=("adaptive", "fixed"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--val-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale-aug", action="store_true")
    ap.add_argument("--gray", type=float, default=0.0, help="随机灰度概率")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA 衰减系数，0 表示不用；另存 best_ema.pth")
    ap.add_argument("--head", choices=tuple(CHANNELS), default="density",
                    help="density：1x1 卷积直接输出密度；iso/aniso：每个 1/8 单元输出一个各向同性/轴对齐各向异性高斯基元")
    ap.add_argument("--free", action="store_true", help="高斯头不加约束（只用于 iso）：中心偏移与尺度无界")
    ap.add_argument("--loss", choices=("mse", "bayes"), default="mse",
                    help="mse：与高斯平滑密度图逐像素比较；bayes：Bayesian Loss，直接使用标注点")
    ap.add_argument("--render", type=int, default=STRIDE, help="高斯头训练时的渲染步长（像素），须整除 8")
    ap.add_argument("--overfit", type=int, default=0, help="调试：只用前 N 张图训练并在其上验证")
    a = ap.parse_args()
    a.kind = a.kind or {"A": "adaptive", "B": "fixed"}[a.part]
    assert STRIDE % a.render == 0 and (a.render == STRIDE or (a.head != "density" and a.loss == "bayes"))
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.backends.cudnn.benchmark = True
    out = ROOT / "results" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))

    train = GPUData(a.part, "train", a.kind, min_side=a.crop, full=a.scale_aug, points=a.loss == "bayes")
    val = GPUData(a.part, "val", a.kind)
    if a.overfit:
        for k in ("img", "den", "count", "full", "side", "pts"):
            setattr(train, k, getattr(train, k)[:a.overfit])
        val = train
    print(f"train={len(train.img)} val={len(val.img)} mem={torch.cuda.memory_allocated() / 1e9:.1f}GB", flush=True)

    model = CountNet(a.head, free=a.free, nonneg=a.loss == "bayes").cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * -(-len(train.img) // a.batch)
    warm = min(200, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + np.cos(np.pi * s / steps)) * 0.99 + 0.01))
    ema = copy.deepcopy(model).eval().requires_grad_(False) if a.ema else None
    best, best_ema, step, t0 = float("inf"), float("inf"), 0, time.time()
    with open(out / "log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "lr", "train_loss", "train_crop_mae", "val_mae", "val_rmse", "val_bias", "sec",
                      "ema_mae", "ema_rmse", "ema_bias"])
        for ep in range(1, a.epochs + 1):
            losses, maes = [], []
            order = rng.permutation(len(train.img))
            for k in range(0, len(order), a.batch):
                make = train.batch_scaled if a.scale_aug else train.batch
                x, d, pts = make(order[k:k + a.batch], a.crop, rng)
                if a.gray:
                    x = torch.stack([to_gray(v) if rng.random() < a.gray else v for v in x])
                with torch.autocast("cuda", torch.bfloat16):
                    y = model(x) if a.render == STRIDE else model(x, stride=a.render)
                y = y.float()
                loss = F.mse_loss(y, d * SCALE) if a.loss == "mse" else bayes_loss(y / SCALE, pts, a.render)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                step += 1
                if ema:
                    m = min(a.ema, (1 + step) / (10 + step))
                    with torch.no_grad():
                        torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - m)
                losses.append(loss.detach())
                maes.append((y.detach().sum((1, 2, 3)) / SCALE - d.sum((1, 2, 3))).abs().mean())
            tl, tm = torch.stack(losses).mean().item(), torch.stack(maes).mean().item()
            if not np.isfinite(tl):
                raise RuntimeError(f"loss 非有限值，epoch {ep}")
            v = w = ("", "", "")
            if ep % a.val_every == 0 or ep == a.epochs:
                v = validate(model, val)
                if v[0] < best:
                    best = v[0]
                    torch.save({"model": model.state_dict(), "epoch": ep, "val_mae": v[0],
                                "args": vars(a)}, out / "best.pth")
                if ema:
                    w = validate(ema, val)
                    if w[0] < best_ema:
                        best_ema = w[0]
                        torch.save({"model": ema.state_dict(), "epoch": ep, "val_mae": w[0],
                                    "args": vars(a)}, out / "best_ema.pth")
            log.writerow([ep, opt.param_groups[0]["lr"], tl, tm, *v, round(time.time() - t0, 1), *w])
            f.flush()
            if ep % 10 == 0 or ep <= 2:
                print(f"ep {ep} loss={tl:.4f} crop_mae={tm:.2f} val={v} best={best:.2f} ema={w} best_ema={best_ema:.2f} "
                      f"{time.time() - t0:.0f}s", flush=True)
    torch.save({"model": model.state_dict(), "epoch": a.epochs, "args": vars(a)}, out / "last.pth")


if __name__ == "__main__":
    main()
