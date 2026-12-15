#!/bin/bash
# Part A 改进消融：基线 / +随机缩放 / +随机缩放+随机灰度，各 2 个种子，均记录 EMA。只用 train/val。
cd "$(dirname "$0")/.."
export PY=${PY:-/root/venv_crowd/bin/python} OMP_NUM_THREADS=1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
fail=0
for seed in 0 1; do
  say "种子 $seed 开始"; pids=()
  for cfg in base scale scalegray; do
    case $cfg in base) x="";; scale) x="--scale-aug";; scalegray) x="--scale-aug --gray 0.2";; esac
    n=impA_${cfg}_s$seed; mkdir -p results/$n
    $PY src/train_csrnet.py --part A --lr 3e-5 --ema 0.999 --seed $seed $x --name $n > results/$n/train.log 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || { say "种子 $seed 有训练失败"; fail=1; }; done
  say "种子 $seed 结束"
done
[ $fail = 0 ] && say "全部完成" || say "失败，见各 train.log"
