"""核对 ShanghaiTech 标注：数量、坐标越界、通道数、重复图像。"""
import hashlib, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.io import loadmat

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/ShanghaiTech")
hashes = defaultdict(list)
for part in "AB":
    for split in ("train", "test"):
        d = root / f"part_{part}_final" / f"{split}_data"
        counts, sizes, oob, gray, mismatch = [], [], 0, 0, []
        for p in sorted((d / "images").glob("*.jpg")):
            info = loadmat(d / "ground_truth" / f"GT_{p.stem}.mat")["image_info"][0, 0][0, 0]
            pts = np.asarray(info[0], float).reshape(-1, 2)
            if len(pts) != int(info[1].squeeze()):
                mismatch.append(p.name)
            im = Image.open(p); im.load(); w, h = im.size
            oob += int(((pts < 0) | (pts >= [w, h])).any(1).sum())
            gray += im.mode != "RGB"
            counts.append(len(pts)); sizes.append((w, h))
            hashes[hashlib.md5(im.convert("RGB").tobytes()).hexdigest()].append(f"{part}/{split}/{p.name}")
        c = np.array(counts); s = np.array(sizes)
        print(f"{part}/{split}: n={len(c)} heads={c.sum()} min/mean/max={c.min()}/{c.mean():.1f}/{c.max()} "
              f"size {s.min(0)}~{s.max(0)} gray={gray} out_of_bounds={oob} count_mismatch={mismatch}")
print("duplicates:", [v for v in hashes.values() if len(v) > 1])
