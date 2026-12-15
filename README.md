# Crowd Counting in Plaza Scenes (ShanghaiTech)

Course project for *Digital Image Processing*: four crowd-counting methods implemented and compared on ShanghaiTech Part A/B.

| Method | Code | Notes |
|---|---|---|
| HOG+SVM pedestrian detection | `src/hog_baseline.py`, `src/preprocess.py` | OpenCV pretrained detector; ablation of filtering, histogram equalization, CLAHE and Otsu foreground masking; head-localization F1 with a mirrored-annotation chance control |
| Hand-crafted feature regression | `src/feature_regression.py` | Per-patch foreground, edge, texture and color features; ridge regression / SVR |
| YOLOv8 detection | `src/yolo_baseline.py` | YOLOv8x (COCO-pretrained, person class), no fine-tuning |
| CSRNet density-map regression | `src/csrnet.py`, `src/train_csrnet.py`, `src/evaluate.py` | VGG-16 front end + dilated back end; on Part A, additional random scaling, random grayscale and EMA |

An exploratory experiment not included in the paper: a Gaussian-primitive output head with Bayesian loss (`src/gauss_head.py`, `src/bayes_loss.py`, `src/run_gauss_A.sh`). On the Part A validation set it did not outperform the training recipe above.

The paper (in Chinese) is `paper/main.pdf` (XeLaTeX, build with `latexmk`); figures are in `results/figures/`.

## Test-set results (MAE)

| Method | Part A | Part B |
|---|---|---|
| HOG+SVM (configuration selected by dev-set MAE) | 245.5 | 54.1 |
| YOLOv8x | 161.2 | 47.4 |
| CSRNet | 91.7 | 9.6 |
| CSRNet + random scaling + random grayscale + EMA (two seeds) | 75.7 / 71.3 | — |

## Reproduction

1. Download the ShanghaiTech dataset and extract it to `data/ShanghaiTech/part_A_final` and `part_B_final`.
2. Environment: Python 3.12, PyTorch 2.8, other packages in `requirements.txt`. YOLOv8 uses a separate environment; see `src/setup_yolo.sh`.
3. Splits and density maps: `python src/make_splits.py`, then `python src/density.py`. The rule for removing train/test duplicate images is in `make_splits.py`.
4. Training and evaluation: `bash src/run_all.sh` (HOG ablation + CSRNet), `bash src/run_improve_A.sh` (Part A improvements), `bash src/run_tests.sh` (test-set evaluation and figures).
5. Unit tests: `python -m pytest tests src/test_gauss.py -q`.

All hyperparameters are selected on the training and validation sets only; the test set is evaluated once, after the configuration is fixed. The dataset, model weights and caches are not included in this repository.
