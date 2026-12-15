"""由 results/ 下的 JSON 生成论文表格与数字宏：paper/generated.tex。"""
import json

import numpy as np

from dataset import ROOT, image_path, load_image

R = ROOT / "results"
cmp_ = json.loads((R / "comparison.json").read_text())
dev, test = (json.loads((R / "hog" / f"{n}.json").read_text()) for n in ("dev", "test"))
sel = json.loads((R / "csrnet_selected.json").read_text())
ev = {p: json.loads((R / sel[p] / f"eval_{p}_test.json").read_text()) for p in "AB"}
NAMES = {"none": "无预处理", "gaussian3": r"高斯 $3\times3$", "gaussian5": r"高斯 $5\times5$",
         "median3": r"中值 $3\times3$", "bilateral": "双边滤波", "hist_eq": "直方图均衡", "clahe": "CLAHE",
         "clahe+gaussian3": r"CLAHE+高斯 $3\times3$", "otsu_mask": "Otsu 前景筛选"}
out = []


def macro(k, v):
    out.append(rf"\newcommand{{\{k}}}{{{v}}}")


def table(name, body):
    out.append(rf"\newcommand{{\{name}}}{{%" + "\n" + body + "}")


for p in "AB":
    c = cmp_[p]["CSRNet"]
    h, f = cmp_[p]["HOG+SVM (dev MAE)"], cmp_[p]["HOG+SVM (dev F1)"]
    macro(f"CsrMae{p}", f"{c['MAE']:.1f}"); macro(f"CsrRmse{p}", f"{c['RMSE']:.1f}")
    macro(f"CsrCi{p}", f"{c['CI'][0]:.1f}\\text{{--}}{c['CI'][1]:.1f}")
    macro(f"HogMae{p}", f"{h['MAE']:.1f}"); macro(f"HogFMae{p}", f"{f['MAE']:.1f}")
    macro(f"Psnr{p}", f"{ev[p]['PSNR']:.1f}"); macro(f"Ssim{p}", f"{ev[p]['SSIM']:.3f}")
    macro(f"CsrEpoch{p}", ev[p]["epoch"]); macro(f"ConstMae{p}", f"{cmp_[p]['constant_MAE']:.1f}")
    macro(f"Drop{p}", f"{100 * (1 - c['MAE'] / h['MAE']):.0f}\\%")
    t = test[p]["by_MAE"]
    macro(f"HogF{p}", f"{t['F1']:.3f}"); macro(f"HogChance{p}", f"{t['F1_chance']:.3f}")
    q = np.array_split(sorted(t["per_image"], key=lambda r: r["gt"]), 4)
    rec = [sum(r["tp"] for r in x) / sum(r["gt"] for r in x) for x in q]
    macro(f"RecLow{p}", f"{100 * rec[0]:.0f}\\%"); macro(f"RecHigh{p}", f"{100 * rec[-1]:.0f}\\%")

YOLO = "YOLOv8 (dev MAE)" in cmp_["A"]
if YOLO:
    ytest = json.loads((R / "yolo" / "test.json").read_text())
    for p in "AB":
        y, t = cmp_[p]["YOLOv8 (dev MAE)"], ytest[p]["by_MAE"]
        macro(f"YoloMae{p}", f"{y['MAE']:.1f}"); macro(f"YoloFMae{p}", f"{cmp_[p]['YOLOv8 (dev F1)']['MAE']:.1f}")
        macro(f"YoloF{p}", f"{t['F1']:.3f}"); macro(f"YoloChance{p}", f"{t['F1_chance']:.3f}")
        macro(f"YoloSize{p}", t["size"]); macro(f"YoloThr{p}", f"{t['thr']:g}")
        macro(f"YoloRatio{p}", f"{y['MAE'] / cmp_[p]['CSRNet']['MAE']:.1f}")
        q = cmp_["relative_error_by_quartile"][p]["yolo"]
        macro(f"YoloRelLow{p}", f"{q[0]:.0f}\\%"); macro(f"YoloRelHigh{p}", f"{q[-1]:.0f}\\%")

FEAT_ROWS = (R / "featreg" / "test.json").exists()  # T3 特征回归加入主表
if FEAT_ROWS:
    _ft = json.loads((R / "featreg" / "test.json").read_text())
    for p in "AB":
        for k in ("ridge", "svr"):
            cmp_[p][f"feat {k}"] = {m: _ft[p][k][m] for m in ("MAE", "RMSE", "NAE")}

L = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc}\toprule",
     r"& \multicolumn{3}{c}{Part A（182 张）} & \multicolumn{3}{c}{Part B（316 张）}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"方法 & MAE & RMSE & 相对误差 & MAE & RMSE & 相对误差\\\midrule",
     f"恒定预测（开发集均值） & {cmp_['A']['constant_MAE']:.1f} & -- & -- & {cmp_['B']['constant_MAE']:.1f} & -- & --" + r"\\"]
for k, n in (("HOG+SVM (dev F1)", "HOG+SVM（按 F1 选参）"), ("HOG+SVM (dev MAE)", "HOG+SVM（按 MAE 选参）"),
             *((("feat ridge", "特征回归（岭回归）"), ("feat svr", "特征回归（SVR）")) if FEAT_ROWS else ()),
             *((("YOLOv8 (dev F1)", "YOLOv8（按 F1 选参）"), ("YOLOv8 (dev MAE)", "YOLOv8（按 MAE 选参）")) if YOLO else ()),
             ("CSRNet", r"\textbf{CSRNet（本文训练）}")):
    cells = [x for p in "AB" for x in (f"{cmp_[p][k]['MAE']:.1f}", f"{cmp_[p][k]['RMSE']:.1f}",
                                       f"{100 * cmp_[p][k]['NAE']:.1f}\\%")]
    L.append(n + " & " + " & ".join(cells) + r"\\")
L += [r"\midrule", r"MCNN（文献\cite{zhang2016mcnn}） & 110.2 & 173.2 & -- & 26.4 & 41.3 & --\\",
      r"CSRNet（文献\cite{li2018csrnet}） & 68.2 & 115.0 & -- & 10.6 & 16.0 & --\\", r"\bottomrule\end{tabular*}"]
table("TabMain", "\n".join(L))

L = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc}\toprule",
     r"& \multicolumn{3}{c}{Part A} & \multicolumn{3}{c}{Part B}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"预处理 & F1 & 随机对照 & MAE & F1 & 随机对照 & MAE\\\midrule"]
best = {p: max(dev[p]["preprocess"], key=lambda n: dev[p]["preprocess"][n]["F1"]) for p in "AB"}
for n in dev["A"]["preprocess"]:
    cells = []
    for p in "AB":
        r = dev[p]["preprocess"][n]
        f = f"{r['F1']:.3f}"
        cells += [rf"\textbf{{{f}}}" if best[p] == n else f, f"{r['F1_chance']:.3f}", f"{r['MAE']:.1f}"]
    L.append(NAMES[n] + " & " + " & ".join(cells) + r"\\")
L.append(r"\bottomrule\end{tabular*}")
table("TabPre", "\n".join(L))

pres = ["none", "gaussian3", "gaussian5", "median3", "bilateral"]
L = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llccccc}\toprule", "数据 & 噪声 & " + " & ".join(NAMES[n] for n in pres) + r"\\\midrule"]
for p in "AB":
    for k, n in (("clean", "无"), ("gauss20", r"高斯 $\sigma=20$"), ("sp5", r"椒盐 5\%")):
        v = [dev[p]["noise"][f"{k}/{x}"]["F1"] for x in pres]
        L.append(f"Part {p} & {n} & " + " & ".join(rf"\textbf{{{x:.3f}}}" if x == max(v) else f"{x:.3f}" for x in v) + r"\\")
L.append(r"\bottomrule\end{tabular*}")
table("TabNoise", "\n".join(L))
NZ = {"clean": "Clean", "gauss20": "Gauss", "sp5": "Sp"}
FL = {"none": "None", "gaussian5": "GaussFive", "median3": "Median", "bilateral": "Bilateral"}
for k, kn in NZ.items():
    for x, xn in FL.items():
        macro(f"NoiseB{kn}{xn}", f"{dev['B']['noise'][f'{k}/{x}']['F1']:.3f}")

FEAT = (R / "featreg" / "test.json").exists()
if FEAT:
    fdev, ftest = (json.loads((R / "featreg" / f"{n}.json").read_text()) for n in ("dev", "test"))
    for p in "AB":
        for k, kn in (("ridge", "Ridge"), ("svr", "Svr")):
            macro(f"Feat{kn}Mae{p}", f"{ftest[p][k]['MAE']:.1f}"); macro(f"Feat{kn}P{p}", ftest[p][k]["P"])
        ab = {("无" + a["without"]) if "without" in a else "+".join(a["groups"]): a["MAE"] for a in fdev[p]["ablation"]}
        macro(f"FeatAll{p}", f"{fdev[p]['ridge']['MAE']:.1f}")
        macro(f"FeatNoTex{p}", f"{ab['无纹理']:.1f}"); macro(f"FeatFgOnly{p}", f"{ab['前景']:.1f}")
        macro(f"FeatNoColor{p}", f"{ab['无颜色与位置']:.1f}")

rows = ev["A"]["per_image"]
g = []
for r in rows:
    a = load_image(image_path("A", "test", r["stem"])).astype(int)
    g.append(np.abs(a - a.mean(2, keepdims=True)).mean() < 2)
g, e = np.array(g), np.array([abs(r["pred"] - r["gt"]) for r in rows])
macro("GrayN", int(g.sum())); macro("GrayMae", f"{e[g].mean():.1f}"); macro("ColorMae", f"{e[~g].mean():.1f}")
for s, k in (("IMG_173", "Dup"), ("IMG_1", "One"), ("IMG_101", "OneOOne"), ("IMG_50", "Fifty"), ("IMG_8", "Eight"), ("IMG_117", "Top")):
    r = next(r for r in rows if r["stem"] == s)
    macro(f"Pred{k}", f"{r['pred']:.0f}"); macro(f"Gt{k}", r["gt"])
(ROOT / "paper" / "generated.tex").write_text("% 由 src/paper_tables.py 自动生成，请勿手改\n" + "\n".join(out) + "\n")
print("\n".join(x for x in out if x.count("\n") == 0))
