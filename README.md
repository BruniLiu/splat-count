<div align="center">

# Crowd Counting in Plaza Scenes

**From hand-crafted detectors to density regression — where does each approach break down?**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.14-5C3EE8?logo=opencv&logoColor=white)
![Ultralytics](https://img.shields.io/badge/YOLOv8-8.4-111F68)
![Dataset](https://img.shields.io/badge/Dataset-ShanghaiTech-2E8B57)

[Results](#results) · [Key findings](#key-findings) · [Getting started](#getting-started) · [Usage](#usage) · [Paper](paper/paper.pdf)

</div>

<p align="center">
  <img src="results/figures/qualitative.png" width="92%" alt="Qualitative comparison"/>
  <br/>
  <em>Test images from ShanghaiTech Part B (top three rows) and Part A (bottom three rows). Blue boxes match an annotated head, orange boxes do not.</em>
</p>

This repository compares four single-image crowd counting methods on **ShanghaiTech Part A (dense) and Part B (sparse)** under one protocol: the same data splits, the same metrics, and hyperparameters chosen only on training and validation data.

| | Method | Idea |
|---|---|---|
| 🔍 | **HOG + linear SVM** | Classic sliding-window pedestrian detector; count = number of boxes |
| 🧩 | **Hand-crafted feature regression** | Foreground, edge, texture and color features per patch → ridge / SVR |
| 🎯 | **YOLOv8x** | Modern deep detector (COCO-pretrained, person class) |
| 🌡️ | **CSRNet** | Density-map regression; count = integral of the predicted map |

> Course project for *Digital Image Processing*. The accompanying paper is written in Chinese: [`paper/paper.pdf`](paper/paper.pdf).

## Highlights

- **Leak-free splits.** Six photographs in Part A appear in both the official training and test sets. They are removed from training; the test set is untouched.
- **Detection you can trust.** Besides MAE, detectors are scored by head-localization F1 against a *mirrored-annotation chance control*, which exposes counts that look accurate only because false positives cancel misses.
- **Preprocessing ablation.** Gaussian / median / bilateral filtering, histogram equalization, CLAHE and Otsu foreground masking, on clean and noisy images.
- **Failure analysis.** Recall as a function of head spacing shows why detection fails in dense crowds; per-image error maps show where density regression fails.

## Results

Test-set counting error. MAE and RMSE are in people per image; the paper calls RMSE "MSE", following the crowd-counting literature.

| Method | Part A MAE | Part A RMSE | Part B MAE | Part B RMSE |
|---|---:|---:|---:|---:|
| Constant (dev-set mean) | 306.8 | – | 71.9 | – |
| HOG + SVM | 245.5 | 369.8 | 54.1 | 82.5 |
| Feature regression (SVR) | 160.6 | 238.3 | 29.4 | 44.4 |
| YOLOv8x (zero-shot) | 161.2 | 246.6 | 47.4 | 68.7 |
| CSRNet | 91.7 | 136.2 | **9.6** | **15.2** |
| CSRNet + scale/gray aug. + EMA | **73.5**¹ | 114.8¹ | – | – |

¹ Mean of two seeds (75.7 / 71.3). Both are better than plain CSRNet with paired-bootstrap 95% CIs that exclude zero.

<details>
<summary>Published numbers for reference</summary>

| Method | Part A MAE | Part B MAE |
|---|---:|---:|
| MCNN (Zhang et al., 2016) | 110.2 | 26.4 |
| CSRNet (Li et al., 2018) | 68.2 | 10.6 |

Our training sets are smaller (duplicates removed, 10% held out for validation), so the numbers are not strictly comparable.
</details>

## Key findings

<p align="center">
  <img src="results/figures/recall_spacing.png" width="80%" alt="Recall vs head spacing"/>
</p>

1. **Better features do not fix dense crowds.** At 20–80 px head spacing YOLOv8 recalls 74% (A) / 79% (B) of heads, versus 35% / 54% for HOG. Below 10 px both collapse: YOLOv8 23% / 13%, HOG 8% / 9%. In Part A, 23% of all heads are that crowded. The bottleneck is the *one-box-per-person* representation, not only the features.
2. **A low MAE can hide a broken detector.** Tuned for MAE on Part A, HOG+SVM reaches a test localization F1 of only 0.271, while the chance control already scores 0.235.
3. **Otsu foreground masking helps sparse scenes.** On Part B (train+val) it raises F1 from 0.354 to 0.388 and lowers MAE from 71.0 to 56.1. Equalization and CLAHE barely matter, because HOG block normalization already absorbs local contrast.
4. **Density regression fails differently.** CSRNet's largest Part A errors come from extremely dense bands, foliage textures mistaken for distant heads (grayscale photos are worst), and inconsistent annotations: the same photo is labelled 483 people in the test set and 707 in the training set.

## Getting started

### Installation

```bash
git clone https://github.com/BruniLiu/splat-count.git
cd splat-count
pip install -r requirements.txt          # PyTorch 2.8 + torchvision assumed preinstalled (CUDA build)
```

YOLOv8 runs in a separate virtual environment to avoid OpenCV conflicts:

```bash
bash src/setup_yolo.sh                    # creates /root/venv_yolo and downloads yolov8x.pt into weights/
```

> `opencv-python-headless` is pinned to 4.x: OpenCV 5 no longer ships `HOGDescriptor`.

### Data

Download [ShanghaiTech](https://github.com/desenzhou/ShanghaiTechDataset) and arrange it as:

```
data/ShanghaiTech/
├── part_A_final/{train_data,test_data}/{images,ground_truth}
└── part_B_final/{train_data,test_data}/{images,ground_truth}
```

Then build the splits and density maps:

```bash
python src/check_dataset.py   # sanity checks: counts, out-of-bounds points, duplicates
python src/make_splits.py     # data/splits.json: removes train/test duplicates, stratified 10% validation split
python src/density.py         # data/density/: fixed σ=15 (Part B) and geometry-adaptive kernels (Part A)
```

## Usage

Every method follows the same two-step protocol: `dev` selects hyperparameters on train+val, then `test` evaluates the frozen configuration once.

```bash
# HOG + SVM: preprocessing ablation and threshold / NMS search
python src/hog_baseline.py dev
python src/hog_baseline.py test

# Hand-crafted feature regression: patch size, feature groups, ridge / SVR hyperparameters
python src/feature_regression.py dev
python src/feature_regression.py test

# YOLOv8x (inside the YOLO environment): head-offset calibration, then image size / confidence / NMS search
python src/yolo_baseline.py calib
python src/yolo_baseline.py dev
python src/yolo_baseline.py test
```

**CSRNet** keeps the whole training set on the GPU; cropping, flipping and scaling are done there as well.

```bash
# Baseline
python src/train_csrnet.py --part B --lr 1e-5 --name csrnet_B

# Improved Part A recipe
python src/train_csrnet.py --part A --lr 3e-5 --ema 0.999 --scale-aug --gray 0.2 --name csrnet_A_aug

# Evaluate: MAE / RMSE / PSNR / SSIM with bootstrap CI, per-image results saved to JSON
python src/evaluate.py --run csrnet_A_aug --part A --split test --ckpt best_ema.pth
```

**End-to-end scripts** (set `PY` to your interpreter if it differs from the default):

| Script | What it runs |
|---|---|
| `src/run_all.sh` | HOG ablation + CSRNet training for both parts, two learning rates |
| `src/run_improve_A.sh` | Part A augmentation ablation (3 configs × 2 seeds) |
| `src/run_tests.sh` | Model selection on validation, test-set evaluation, all figures and LaTeX tables |

Build the paper with `bash paper/build.sh` (XeLaTeX; see `src/setup_latex.sh`).

## Experimental: Gaussian-primitive head

`src/gauss_head.py` and `src/bayes_loss.py` replace CSRNet's 1×1 output layer with one 2-D Gaussian primitive per 8×8 cell (weight, sub-cell offset, scale), rendered additively. Each kernel is normalized, so the count equals the sum of the weights at any render resolution. These heads are trained with the Bayesian loss of Ma et al. (2019), a simplified, grid-anchored take on GDSNet:

```bash
python src/train_csrnet.py --part A --loss bayes --head iso --render 4 ...   # also: --head aniso, --head iso --free
python -m pytest src/test_gauss.py -q                                          # count conservation, gradcheck, constraints
```

On the Part A validation set these variants did **not** beat the augmentation recipe above: differences stayed within seed-to-seed variance. They are kept for reference and are not part of the paper.

## Project structure

```
├── src/
│   ├── dataset.py, make_splits.py, density.py   # data loading, splits, density maps
│   ├── preprocess.py, hog_baseline.py           # traditional detection pipeline
│   ├── feature_regression.py                    # hand-crafted feature regression
│   ├── yolo_baseline.py                         # YOLOv8 detection baseline
│   ├── csrnet.py, train_csrnet.py, evaluate.py  # density-map regression
│   ├── gauss_head.py, bayes_loss.py             # experimental Gaussian head
│   └── compare.py, fig_*.py, plot_*.py, paper_*.py  # figures and LaTeX tables
├── tests/                 # unit tests for data, augmentation and HOG utilities
├── results/               # metrics (JSON), training logs, figures
├── paper/                 # LaTeX source and compiled PDF
└── doc/                   # assignment brief and project plan
```

Datasets, model weights and caches are not tracked.

## Acknowledgements

- **ShanghaiTech**: Zhang et al., *Single-Image Crowd Counting via Multi-Column Convolutional Neural Network*, CVPR 2016.
- **CSRNet**: Li et al., *Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes*, CVPR 2018.
- **HOG**: Dalal & Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005.
- **YOLOv8**: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- **Bayesian loss**: Ma et al., ICCV 2019. **GDSNet**: Shang et al., NeurIPS 2026.
