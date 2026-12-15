#!/bin/bash
# Part A 上的贝叶斯损失与高斯基元输出头消融。训练配方与选定的 CSRNet 改进配置相同
# （随机缩放 + 随机灰度 0.2 + EMA 0.999，lr 3e-5，500 轮），只改输出头、损失和渲染步长。只用 train/val。
#   B   ：1x1 密度头 + 贝叶斯损失（与基线只差损失）
#   C8  ：各向同性高斯头（有约束）+ 贝叶斯损失，在 1/8 网格上渲染（与 B 只差输出头）
#   C   ：同上，在 1/4 网格上渲染（基元的亚单元位置进入损失）
#   C0  ：C 去掉约束
#   D   ：C 换成轴对齐各向异性高斯（长宽比不超过 3）
cd "$(dirname "$0")/.."
export PY=${PY:-/root/venv_crowd/bin/python} OMP_NUM_THREADS=1
MAXJOBS=${MAXJOBS:-5}
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
common="--part A --lr 3e-5 --ema 0.999 --scale-aug --gray 0.2 --loss bayes"
declare -A V=([B]="--head density" [C8]="--head iso" [C]="--head iso --render 4"
              [C0]="--head iso --free --render 4" [D]="--head aniso --render 4")
fail=0
for seed in ${SEEDS:-0 1}; do
  for v in B C8 C C0 D; do
    while [ "$(jobs -rp | wc -l)" -ge "$MAXJOBS" ]; do wait -n || fail=1; done
    n=gA_${v}_s$seed
    if [ -f results/$n/last.pth ]; then say "$n 已完成，跳过"; continue; fi
    mkdir -p results/$n
    say "开始 $n"
    $PY src/train_csrnet.py $common ${V[$v]} --seed $seed --name $n > results/$n/train.log 2>&1 &
    sleep 60  # 错开启动，避免同时载入数据
  done
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do wait -n || fail=1; done
[ $fail = 0 ] && say "全部完成" || say "有训练失败，见各 train.log"
