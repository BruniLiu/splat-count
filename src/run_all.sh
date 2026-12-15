#!/bin/bash
# 完整流程：HOG 消融与 CSRNet 训练并行 -> 测试 -> 出图。
# 后台运行：setsid nohup bash src/run_all.sh > results/run_all.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
export PY=${PY:-/root/venv_crowd/bin/python} OMP_NUM_THREADS=1
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
say "HOG 消融开始"
$PY src/hog_baseline.py dev > results/hog/dev.log 2>&1 & hog=$!
fail=0
for p in A B; do
  say "CSRNet Part $p 开始"
  pids=()
  for lr in 1e-5 3e-5; do
    n=csrnet_${p}_lr$lr; mkdir -p results/$n
    $PY src/train_csrnet.py --part $p --lr $lr --name $n > results/$n/train.log 2>&1 & pids+=($!)
  done
  for x in "${pids[@]}"; do wait $x || { say "Part $p 训练失败"; fail=1; }; done
  say "CSRNet Part $p 结束"
done
wait $hog || { say "HOG 消融失败"; fail=1; }
say "HOG 消融结束"
[ $fail = 0 ] || { say "有任务失败，不运行测试集"; exit 1; }
bash src/run_tests.sh > results/test.log 2>&1 && say "全部完成" || { say "测试或出图失败，见 results/test.log"; exit 1; }
