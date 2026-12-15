"""在测试集（或 val）上评价 CSRNet 及其高斯头变体：MAE、RMSE、PSNR、SSIM、按人数分段，保存逐图结果。

python src/evaluate.py --run csrnet_A_lr1e-5 --part A --split test
--part 可与训练集不同，用于跨域测试。
PSNR/SSIM：预测图双线性放大到原分辨率（保持总和），与真值按真值最大值归一化后计算。
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

from dataset import DENSITY, MEAN, ROOT, STD, STRIDE, image_path, load_image, load_points, load_split
from gauss_head import CountNet

SCALE = 100.0


def load_model(run, ckpt="best.pth"):
    ck = torch.load(ROOT / "results" / run / ckpt, map_location="cuda", weights_only=True)
    a = ck["args"]  # 早期检查点没有 head/loss 字段，即 CSRNet + MSE
    m = CountNet(a.get("head", "density"), free=a.get("free", False), nonneg=a.get("loss") == "bayes",
                 pretrained=False).cuda().eval()
    m.load_state_dict(ck["model"])
    return m, ck


@torch.no_grad()
def predict(model, img):
    """返回 1/8 分辨率密度图 (h/8, w/8)，以及补边后的尺寸。"""
    h, w = img.shape[:2]
    ph, pw = -(-h // STRIDE) * STRIDE, -(-w // STRIDE) * STRIDE
    x = np.zeros((ph, pw, 3), np.float32)
    x[:h, :w] = (img.astype(np.float32) / 255 - MEAN) / STD
    with torch.autocast("cuda", torch.bfloat16):
        y = model(torch.from_numpy(x.transpose(2, 0, 1))[None].cuda())
    return y[0, 0].float() / SCALE


def quality(pred, gt):
    h, w = gt.shape
    up = F.interpolate(pred[None, None], scale_factor=STRIDE, mode="bilinear", align_corners=False)
    up = (up[0, 0] / STRIDE ** 2).cpu().numpy()[:h, :w]
    m = gt.max()
    a, b = np.clip(up / m, 0, 1), gt / m
    return (10 * np.log10(1 / max(((a - b) ** 2).mean(), 1e-12)),
            structural_similarity(a, b, data_range=1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--part", choices="AB", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="best.pth", help="best.pth 或 best_ema.pth")
    a = ap.parse_args()
    model, ck = load_model(a.run, a.ckpt)
    kind = {"A": "adaptive", "B": "fixed"}[a.part]
    rows = []
    for folder, stem in load_split(a.part, a.split):
        pred = predict(model, load_image(image_path(a.part, folder, stem)))
        gt = np.load(DENSITY / f"{a.part}_{kind}" / folder / f"{stem}.npy")
        p, s = quality(pred, gt)
        rows.append(dict(stem=stem, gt=len(load_points(a.part, folder, stem)),
                         pred=pred.sum().item(), psnr=float(p), ssim=float(s)))
    gt, pr = (np.array([r[k] for r in rows], float) for k in ("gt", "pred"))
    e = pr - gt
    rng = np.random.default_rng(0)
    ci = np.percentile(np.abs(e)[rng.integers(0, len(e), (2000, len(e)))].mean(1), [2.5, 97.5])
    res = dict(run=a.run, ckpt=a.ckpt, part=a.part, split=a.split, epoch=ck["epoch"], n=len(rows),
               MAE=np.abs(e).mean(), MAE_ci95=ci.tolist(), RMSE=np.sqrt((e ** 2).mean()), bias=e.mean(),
               NAE=(np.abs(e) / gt).mean(), PSNR=np.mean([r["psnr"] for r in rows]),
               SSIM=np.mean([r["ssim"] for r in rows]))
    q = np.array_split(np.argsort(gt, kind="stable"), 4)
    res["by_count_quartile"] = [dict(range=[int(gt[i].min()), int(gt[i].max())],
                                     MAE=np.abs(e[i]).mean(), bias=e[i].mean(),
                                     NAE=(np.abs(e[i]) / gt[i]).mean()) for i in q]
    print(json.dumps(res, indent=1, default=float))
    f = ROOT / "results" / a.run / f"eval_{a.part}_{a.split}{'_ema' if a.ckpt == 'best_ema.pth' else ''}.json"
    f.write_text(json.dumps({**res, "per_image": rows}, indent=1, default=float))


if __name__ == "__main__":
    main()
