"""this study Amendment A3.2: r3d D - A on NLST-501 <6 mm using only 3D runs that learned.
A run did not learn if its LIDC-validation candidate scores span < 0.5 (max - min). Validation data only.
Arm D = mean over learned seeds; arm A = mean over all seeds. Same contrast and bootstrap as src/analyze.py.
Runs only when all six 3D runs are evaluated (use --check to list learned runs without computing any result).
Writes results/analysis_a3.json."""
import sys, glob, json, pandas as pd
sys.path.insert(0, "/data/paper17/src"); import analyze as A
H = A.H; D = A.D
def learned(arm, s):
    v = pd.read_csv(f"{D}/cand/{arm}_r3d_s{s}_lidc_val.csv").score; return bool(v.max() - v.min() >= 0.5)
def load_seeds(arm, seeds):
    E = pd.concat([pd.read_csv(f"{D}/eval/{arm}_r3d_s{s}.csv") for s in seeds]); key = ["set", "scan", "row", "col", "z_mm"]
    return E.groupby(key).agg(det_rate=("detected", "mean"), patient=("patient", "first"), diameter=("diameter", "first"), type=("type", "first")).reset_index()
if __name__ == "__main__":
    st = {f"{a}_s{s}": learned(a, s) for a in "AD" for s in (0, 1, 2) if glob.glob(f"{D}/cand/{a}_r3d_s{s}_lidc_val.csv")}
    print("learned:", st)
    if "--check" in sys.argv: sys.exit(0)
    assert len(glob.glob(f"{H}/results/eval_[AD]_r3d_s[012].json")) == 6, "not all six 3D runs are evaluated"
    dS = [s for s in (0, 1, 2) if st[f"D_s{s}"]]
    out = dict(learned=st, d_seeds=dS, a_seeds=[0, 1, 2])
    if dS:
        out["nlst501"] = A.contrast(load_seeds("D", dS), load_seeds("A", [0, 1, 2]), A.small("nlst501"))
        out["lidc_test"] = A.contrast(load_seeds("D", dS), load_seeds("A", [0, 1, 2]), A.small("lidc_test"))
    json.dump(out, open(f"{H}/results/analysis_a3.json", "w"), indent=1); print(json.dumps(out, indent=1))
