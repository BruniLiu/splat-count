"""课程知识点对应的预处理算子，输入输出均为 BGR uint8。"""
import cv2
import numpy as np


def _on_luma(img, fn):
    """只处理亮度通道，避免改变颜色。"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = fn(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def clahe(img):
    return _on_luma(img, cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply)


PREPROCESS = {
    "none": lambda x: x,
    "gaussian3": lambda x: cv2.GaussianBlur(x, (3, 3), 0.8),
    "gaussian5": lambda x: cv2.GaussianBlur(x, (5, 5), 1.4),
    "median3": lambda x: cv2.medianBlur(x, 3),
    "bilateral": lambda x: cv2.bilateralFilter(x, 7, 40, 5),
    "hist_eq": lambda x: _on_luma(x, cv2.equalizeHist),
    "clahe": clahe,
    "clahe+gaussian3": lambda x: cv2.GaussianBlur(clahe(x), (3, 3), 0.8),
}


def foreground_mask(img):
    """梯度幅值 -> 平滑 -> Otsu 阈值 -> 闭、开运算，得到纹理丰富的候选前景 (0/1)。"""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0.8)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    mag = cv2.GaussianBlur(np.minimum(mag, 255), (0, 0), 5)
    _, m = cv2.threshold(mag.astype(np.uint8), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))


def add_noise(img, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "gauss20":
        return np.clip(img + rng.normal(0, 20, img.shape), 0, 255).astype(np.uint8)
    if kind == "sp5":  # 5% 椒盐噪声
        out, r = img.copy(), rng.random(img.shape[:2])
        out[r < 0.025], out[r > 0.975] = 0, 255
        return out
    return img
