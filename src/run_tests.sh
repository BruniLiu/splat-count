#!/bin/bash
# 用验证集选学习率 -> 各部分只测选中的模型 -> HOG 测试 -> 汇总出图
set -e
cd "$(dirname "$0")/.."
PY=${PY:-/root/venv_crowd/bin/python}
$PY - <<'P'
import json, torch
sel = {}
for p in "AB":
    c = {f"csrnet_{p}_lr{lr}": torch.load(f"results/csrnet_{p}_lr{lr}/best.pth", map_location="cpu", weights_only=True)
         for lr in ("1e-5", "3e-5")}
    for k, v in c.items(): print(k, "epoch", v["epoch"], "val MAE", v["val_mae"])
    sel[p] = min(c, key=lambda k: c[k]["val_mae"])
print("selected", sel)
json.dump(sel, open("results/csrnet_selected.json", "w"), indent=1)
P
for p in A B; do
  run=$($PY -c "import json;print(json.load(open('results/csrnet_selected.json'))['$p'])")
  $PY src/evaluate.py --run "$run" --part $p --split test
done
$PY src/hog_baseline.py test
[ -f results/yolo/test.json ] || echo "提示：未找到 YOLOv8 测试结果，对比表与图中不含 YOLOv8（见 src/yolo_baseline.py）"
$PY src/compare.py
mkdir -p paper && $PY src/paper_tables.py && $PY src/plot_failure.py
$PY src/fig_traditional.py && $PY src/plot_density.py && $PY src/fig_recall.py  # 论文图与数字宏已更新，再执行 cd paper && latexmk
