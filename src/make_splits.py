"""固定训练/验证/测试划分：去除与测试集重复的训练图，按人数分层抽取验证集。"""
import json

import numpy as np
from PIL import Image

from dataset import SPLITS, image_path, list_stems, load_points

SEED, VAL_RATIO, DUP_CORR = 2026, 0.10, 0.95


def thumb(part, folder, stem):
    im = Image.open(image_path(part, folder, stem)).convert("L").resize((32, 32), Image.BILINEAR)
    a = np.asarray(im, np.float64).ravel()
    a = a - a.mean()
    return a / np.linalg.norm(a)


def main():
    out = {"_meta": {"seed": SEED, "val_ratio": VAL_RATIO, "dup_corr": DUP_CORR}}
    for part in "AB":
        train, test = list_stems(part, "train"), list_stems(part, "test")
        tr = np.array([thumb(part, "train", s) for s in train])
        te = np.array([thumb(part, "test", s) for s in test])
        leak = [(train[i], test[j]) for i, j in np.argwhere(tr @ te.T > DUP_CORR)]
        inner = [(train[i], train[j]) for i, j in np.argwhere(np.triu(tr @ tr.T, 1) > DUP_CORR)]
        removed = {a for a, _ in leak}
        pinned = {s for pair in inner for s in pair}  # 训练集内部重复图只留在训练折
        keep = [s for s in train if s not in removed]
        pool = sorted((s for s in keep if s not in pinned),
                      key=lambda s: (len(load_points(part, "train", s)), s))
        rng = np.random.default_rng(SEED)
        bins = np.array_split(np.array(pool), round(VAL_RATIO * len(keep)))
        val = {str(rng.choice(b)) for b in bins}  # 每个人数分箱抽一张
        out[part] = {"train": [s for s in keep if s not in val],
                     "val": [s for s in keep if s in val], "test": test,
                     "removed_duplicates_of_test": leak, "duplicates_within_train": inner}
        for k in ("train", "val", "test"):
            c = [len(load_points(part, "test" if k == "test" else "train", s)) for s in out[part][k]]
            print(f"{part}/{k}: n={len(c)} mean={np.mean(c):.1f} median={np.median(c):.0f} "
                  f"range={min(c)}-{max(c)}")
        print(f"  removed={leak}\n  pinned={inner}")
    SPLITS.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
