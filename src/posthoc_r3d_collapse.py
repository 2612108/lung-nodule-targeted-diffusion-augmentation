"""Post hoc (NOT in the protocol): arm D r3d seed 1 collapsed. (1) score diagnostics on LIDC validation; (2) D - A with seed 1 removed from BOTH arms.
Uses contrast() of the frozen analyze.py unchanged. Writes results/posthoc_r3d_collapse.json; analysis.json stays the protocol result."""
import sys, json, pandas as pd
sys.path.insert(0, "/data/paper17/src"); from analyze import contrast
D = "/data/paper17/data"; out = {"val_scores": {}, "per_seed": {}, "without_seed1": {}}
key = ["set", "scan", "row", "col", "z_mm"]
def load(a, seeds):
    E = pd.concat([pd.read_csv(f"{D}/eval/{a}_r3d_s{s}.csv") for s in seeds])
    return E.groupby(key).agg(det_rate=("detected", "mean"), patient=("patient", "first"), diameter=("diameter", "first"), type=("type", "first")).reset_index()
for a in "AD":
    for s in range(3):
        c = pd.read_csv(f"{D}/cand/{a}_r3d_s{s}_lidc_val.csv").score
        out["val_scores"][f"{a}_s{s}"] = dict(n=len(c), distinct=int(c.nunique()), p50=float(c.median()), max=float(c.max()), share_modal=float(c.value_counts(normalize=True).iloc[0]))
M = {"nlst_lt6": lambda m: (m.set == "nlst501") & (m.diameter < 6), "nlst_ge6": lambda m: (m.set == "nlst501") & (m.diameter >= 6),
     "lidc_lt6": lambda m: (m.set == "lidc_test") & (m.diameter < 6), "lidc_ge6": lambda m: (m.set == "lidc_test") & (m.diameter >= 6)}
for s in range(3): out["per_seed"][s] = {k: contrast(load("D", [s]), load("A", [s]), f) for k, f in M.items()}
out["without_seed1"] = {k: contrast(load("D", [0, 2]), load("A", [0, 2]), f) for k, f in M.items()}
json.dump(out, open("/data/paper17/results/posthoc_r3d_collapse.json", "w"), indent=1)
for k, v in out["val_scores"].items(): print(k, v)
f = lambda v: f"n={v['n']} D={v['sens_x']:.3f} A={v['sens_y']:.3f} diff={v['diff']*100:+.1f} [{v['ci'][0]*100:+.1f},{v['ci'][1]*100:+.1f}]"
for s in range(3): print("seed", s, {k: f(v) for k, v in out["per_seed"][s].items()})
print("no s1", {k: f(v) for k, v in out["without_seed1"].items()})
