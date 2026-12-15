#!/bin/bash
# YOLOv8 对比实验的独立环境（与训练环境分开，避免 OpenCV 冲突）。需在项目根目录运行。
set -e
V=${V:-/root/venv_yolo}
uv venv -q --system-site-packages $V
uv pip install -q --python $V/bin/python ultralytics==8.4.239 torch==2.15.0 torchvision==0.29.2 scipy==1.18.1
# ultralytics 会装 opencv-python，换成无界面版
uv pip uninstall -q --python $V/bin/python opencv-python || true
uv pip install -q --python $V/bin/python --reinstall-package opencv-python-headless opencv-python-headless==4.14.0.94
export YOLO_CONFIG_DIR=$PWD/weights/ultralytics_cfg; mkdir -p "$YOLO_CONFIG_DIR"
$V/bin/python -c "from ultralytics import settings; settings.update({'sync': False})"
[ -s weights/yolov8x.pt ] || curl -sSL -f -o weights/yolov8x.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x.pt
echo "3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8  weights/yolov8x.pt" | sha256sum -c
