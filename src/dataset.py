"""ShanghaiTech 读取、划分加载与训练用 Dataset。"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ShanghaiTech"
DENSITY = ROOT / "data" / "density"
SPLITS = ROOT / "data" / "splits.json"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet，配合 VGG16 预训练权重
STD = np.array([0.229, 0.224, 0.225], np.float32)
STRIDE = 8  # CSRNet 输出为输入的 1/8


def image_path(part, folder, stem):
    return DATA / f"part_{part}_final" / f"{folder}_data" / "images" / f"{stem}.jpg"


def list_stems(part, folder):
    d = image_path(part, folder, "x").parent
    return sorted((p.stem for p in d.glob("*.jpg")), key=lambda s: int(s.split("_")[1]))


def load_image(path):
    return np.asarray(Image.open(path).convert("RGB"))


def load_points(part, folder, stem):
    """返回全部官方标注点 (N, 2)，列为 x, y，包含越界点。"""
    mat = image_path(part, folder, stem).parents[1] / "ground_truth" / f"GT_{stem}.mat"
    return np.asarray(loadmat(mat)["image_info"][0, 0][0, 0][0], np.float64).reshape(-1, 2)


def in_bounds(points, h, w):
    x, y = points[:, 0], points[:, 1]
    return (x >= 0) & (x < w) & (y >= 0) & (y < h)


def load_split(part, split):
    """split: train / val / test。返回 [(folder, stem), ...]。"""
    folder = "test" if split == "test" else "train"
    return [(folder, s) for s in json.loads(SPLITS.read_text())[part][split]]


def pool_density(density, stride=STRIDE):
    """按块求和下采样，人数不变；尺寸须为 stride 的整数倍。"""
    h, w = density.shape
    assert h % stride == 0 and w % stride == 0, (h, w)
    return density.reshape(h // stride, stride, w // stride, stride).sum((1, 3))


class CrowdDataset(Dataset):
    """训练：随机裁剪 + 水平翻转。验证/测试：整图，右下补边到 8 的倍数。

    返回 image(3,H,W)、density(1,H/8,W/8)、count。
    count 在训练时为裁剪块密度积分，在验证/测试时为官方人数（含越界点）。
    """

    def __init__(self, part, split, kind, crop=None):
        self.part, self.items, self.kind = part, load_split(part, split), kind
        self.train, self.crop = split == "train", crop

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        folder, stem = self.items[i]
        img = load_image(image_path(self.part, folder, stem))
        den = np.load(DENSITY / f"{self.part}_{self.kind}" / folder / f"{stem}.npy")
        count = float(len(load_points(self.part, folder, stem)))
        min_side = self.crop if self.train and self.crop else 1
        h, w = img.shape[:2]
        ph, pw = (max(-(-n // STRIDE) * STRIDE, min_side) for n in (h, w))
        if (ph, pw) != (h, w):
            img = np.pad(img, ((0, ph - h), (0, pw - w), (0, 0)))
            den = np.pad(den, ((0, ph - h), (0, pw - w)))
        if self.train:
            if self.crop:
                c = self.crop
                y = int(torch.randint(ph - c + 1, (1,)))
                x = int(torch.randint(pw - c + 1, (1,)))
                img, den = img[y:y + c, x:x + c], den[y:y + c, x:x + c]
            if torch.rand(1) < 0.5:
                img, den = img[:, ::-1], den[:, ::-1]
            count = float(den.sum(dtype=np.float64))
        x = (img.astype(np.float32) / 255 - MEAN) / STD
        return (torch.from_numpy(x.transpose(2, 0, 1).copy()),
                torch.from_numpy(pool_density(den)[None].astype(np.float32)),
                torch.tensor(count, dtype=torch.float32))
