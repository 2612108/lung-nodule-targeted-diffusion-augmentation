"""this study frozen analysis (Protocol_v1 + A1 + A2). Written and committed before any per-size result was computed.
Input: data/eval/<arm>_<det>_s<seed>.csv (per reference nodule: detected at the LIDC-val 1 FP/scan threshold) and results/eval_*.json.
Detectors: 11n, 26n (YOLO, arms A-E), r3d (3D RetinaNet, arms A and D).
Per nodule, detection is averaged over the 3 seeds (seed-averaged score). Arm difference = mean over nodules of the per-nodule difference.
95% CI and two-sided p from a participant-clustered bootstrap (2000 resamples, seed 17); p = 2 * min(P(diff <= 0), P(diff >= 0)).
Primary: NLST-501 reference nodules 3 to <6 mm, D - A, per YOLO detector. Holm over {D-A, D-C, D-B} per YOLO detector (protocol section 7).
D - E (A2.1) and r3d D - A (A2.2) are key secondary, unadjusted.
Superiority: CI lower bound > 0. Meaningful: >= 5 percentage points.
Secondary: LIDC test <6 mm (same contrasts); >= 6 mm sensitivity (NLST, LIDC) non-inferiority margin -3 pp (D - A lower bound > -0.03);
solid-nodule sensitivity (protocol section 5) same margin; CPM overall and by type (seed mean, from eval JSON);
shared-miss Jaccard between 11n and 26n on NLST <6 mm (miss = detected in < 2 of 3 seeds), per arm.
Writes results/analysis.json. Missing runs are listed, not imputed."""
import os, json, glob, numpy as np, pandas as pd
H = "/data/paper17"; D = f"{H}/data"; B = 2000
def load(arm, det):
    fs = sorted(glob.glob(f"{D}/eval/{arm}_{det}_s[0-9].csv"))
    if not fs: return None, 0
    E = pd.concat([pd.read_csv(f) for f in fs]); key = ["set", "scan", "row", "col", "z_mm"]
    g = E.groupby(key).agg(det_rate=("detected", "mean"), patient=("patient", "first"), diameter=("diameter", "first"), type=("type", "first")).reset_index()
    return g, len(fs)
def contrast(X, Y, mask_fn, seed=17):
    key = ["set", "scan", "row", "col", "z_mm"]
    m = X.merge(Y[key + ["det_rate"]], on=key, suffixes=("_x", "_y")); m = m[mask_fn(m)]
    d = (m.det_rate_x - m.det_rate_y).values; pats = m.patient.astype(str).values; up = np.unique(pats)
    idx = {p: np.where(pats == p)[0] for p in up}; rng = np.random.RandomState(seed); bs = np.empty(B)
    for i in range(B):
        s = rng.choice(up, len(up)); ii = np.concatenate([idx[p] for p in s]); bs[i] = d[ii].mean()
    lo, hi = np.percentile(bs, [2.5, 97.5]); p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return dict(n=int(len(d)), n_participants=int(len(up)), sens_x=float(m.det_rate_x.mean()), sens_y=float(m.det_rate_y.mean()),
                diff=float(d.mean()), ci=[float(lo), float(hi)], p=float(p))
def holm(ps):
    o = np.argsort(ps); k = len(ps); adj = np.empty(k); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (k - r) * ps[i])); adj[i] = run
    return adj.tolist()
small = lambda s: (lambda m: (m.set == s) & (m.diameter >= 3) & (m.diameter < 6))
large = lambda s: (lambda m: (m.set == s) & (m.diameter >= 6))
solid = lambda s: (lambda m: (m.set == s) & (m.type == "solid"))
if __name__ == "__main__":
    out = dict(missing=[], detectors={})
    for det, arms in (("11n", "ABCDE"), ("26n", "ABCDE"), ("r3d", "AD")):
        R = {}; res = dict(n_seeds={})
        for a in arms:
            R[a], n = load(a, det); res["n_seeds"][a] = n
            if n < 3: out["missing"].append(f"{a}_{det}: {n}/3 seeds")
        if R.get("D") is None or R.get("A") is None: out["detectors"][det] = res; continue
        res["sens_lt6"] = {s: {a: float(R[a][small(s)(R[a])].det_rate.mean()) for a in arms if R[a] is not None} for s in ("nlst501", "lidc_test")}
        res["primary"] = {}
        for s in ("nlst501", "lidc_test"):
            cs = {f"D-{a}": contrast(R["D"], R[a], small(s)) for a in arms if a != "D" and R[a] is not None}
            fam = [k for k in ("D-A", "D-C", "D-B") if k in cs]
            if det != "r3d" and fam:
                for k, v in zip(fam, holm([cs[k]["p"] for k in fam])): cs[k]["p_holm"] = v
            for v in cs.values(): v["superior"] = v["ci"][0] > 0; v["meaningful"] = v["diff"] >= 0.05
            res["primary" if s == "nlst501" else "lidc_test_lt6"] = cs
        res["harm"] = {f"{s}_{nm}": (lambda c: dict(c, noninferior=c["ci"][0] > -0.03))(contrast(R["D"], R["A"], fn(s)))
                       for s in ("nlst501", "lidc_test") for nm, fn in (("ge6", large), ("solid", solid))}
        cpm = {}
        for a in arms:
            js = [json.load(open(f)) for f in sorted(glob.glob(f"{H}/results/eval_{a}_{det}_s[0-9].json"))]
            if js: cpm[a] = {s: float(np.mean([j[s]["cpm"] for j in js if s in j])) for s in ("lidc_test", "nlst501")}
        res["cpm_seed_mean"] = cpm; out["detectors"][det] = res
    jac = {}
    for a in "ABCDE":
        X, nx = load(a, "11n"); Y, ny = load(a, "26n")
        if X is None or Y is None: continue
        key = ["set", "scan", "row", "col", "z_mm"]; m = X.merge(Y[key + ["det_rate"]], on=key); m = m[small("nlst501")(m)]
        mx, my = m.det_rate_x < 2 / 3 - 1e-9, m.det_rate_y < 2 / 3 - 1e-9
        jac[a] = float((mx & my).sum() / max(1, (mx | my).sum()))
    out["shared_miss_jaccard_nlst_lt6"] = jac
    json.dump(out, open(f"{H}/results/analysis.json", "w"), indent=1); print(json.dumps(out, indent=1)[:3000])
