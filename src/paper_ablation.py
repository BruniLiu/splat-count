"""Part A 改进消融：训练配方（EMA、随机缩放、随机灰度）。
生成 paper/ablation.tex（表与数字宏）。验证 MAE 取各运行 EMA 模型的最低验证 MAE；
测试 MAE 只在配置按验证集均值选定之后计算（evaluate.py --ckpt best_ema.pth）。
python src/paper_ablation.py
"""
import csv
import json

import numpy as np

from dataset import ROOT

R = ROOT / "results"
SEEDS = (0, 1)
ROWS = [("impA_base",), ("impA_scale",), ("impA_scalegray",)]  # EMA / + 随机缩放 / + 随机灰度


def best_ema(run):
    rows = [r for r in csv.DictReader(open(R / run / "log.csv")) if r["ema_mae"]]
    assert int(rows[-1]["epoch"]) == json.loads((R / run / "config.json").read_text())["epochs"], run
    return min(float(r["ema_mae"]) for r in rows)


def test_mae(run):
    f = R / run / "eval_A_test_ema.json"
    return json.loads(f.read_text())["MAE"] if f.exists() else None


def main():
    """Part A 训练配方消融：验证 MAE 取 EMA 模型最低值，测试只评价选中的配置。"""
    res = {pre: dict(val=[best_ema(f"{pre}_s{s}") for s in SEEDS]) for pre, *_ in ROWS}
    for r in res.values():
        r["val_mean"] = float(np.mean(r["val"]))
    sg = res["impA_scalegray"]
    sg["test"] = [test_mae(f"impA_scalegray_s{s}") for s in SEEDS]
    m = {"ImpValMean": sg["val_mean"], "BaseValMean": res["impA_base"]["val_mean"],
         "ScaleValMean": res["impA_scale"]["val_mean"],
         "ImpTestZero": sg["test"][0], "ImpTestOne": sg["test"][1], "ImpTestMean": float(np.mean(sg["test"]))}
    out = ["% 由 src/paper_ablation.py 生成"] + [rf"\newcommand{{\{k}}}{{{v:.1f}}}" for k, v in m.items()]
    (ROOT / "paper" / "ablation.tex").write_text("\n".join(out) + "\n")
    (R / "ablation_A.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)); print(m)


if __name__ == "__main__":
    main()
