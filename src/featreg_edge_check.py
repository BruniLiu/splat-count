import json, sys
sys.path.insert(0, "src")
import numpy as np
import feature_regression as F
cfg = json.loads((F.OUT / "dev.json").read_text())
for part in "AB":
    gt = np.concatenate([F.official_counts(part, s) for s in ("train", "val")])
    cols = F.columns(F.GROUPS)
    s = cfg[part]["svr"]; P = s["P"]
    data = F.features(part, "train", P) + F.features(part, "val", P)
    ext = [{"C": c, "gamma": s["gamma"], "epsilon": 0.1} for c in (3000.0, 10000.0)]
    for hp in ext:
        r = {**hp, "MAE": F.cv_mae("svr", hp, data, gt, cols)[0]}
        print(part, f"P={P} svr 补测", r, flush=True)
        cfg[part].setdefault("edge_check", []).append({"P": P, **r})
        if r["MAE"] < cfg[part]["svr"]["MAE"]:
            cfg[part]["svr"] = {"P": P, **r}
    r = cfg[part]["ridge"]
    if r["alpha"] == min(F.ALPHAS):
        P = r["P"]; data = F.features(part, "train", P) + F.features(part, "val", P)
        for a in (0.001, 0.0001):
            m = F.cv_mae("ridge", {"alpha": a}, data, gt, cols)[0]
            print(part, f"P={P} ridge 补测 alpha={a}", m, flush=True)
            cfg[part].setdefault("edge_check", []).append({"P": P, "alpha": a, "MAE": m})
            if m < cfg[part]["ridge"]["MAE"]:
                cfg[part]["ridge"] = {"P": P, "alpha": a, "MAE": m}
    print(part, "最终选中", cfg[part]["ridge"], cfg[part]["svr"], flush=True)
(F.OUT / "dev.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False, default=float))
