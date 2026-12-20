"""this study Amendment A4.2: five-seed YOLO analysis with a two-level bootstrap (participants; seeds independently per arm).
usage: analyze_a4.py [--seeds 0,1,2,3,4] [--out file]. Refuses to run if any requested run is missing."""
import sys, os, json, argparse, numpy as np, pandas as pd
H = "/data/paper17"; D = f"{H}/data"; B = 2000; KEY = ["set", "scan", "row", "col", "z_mm"]
def mat(arm, det, seeds, lo, hi):
    base = None; cols = []
    for s in seeds:
        e = pd.read_csv(f"{D}/eval/{arm}_{det}_s{s}.csv"); e = e[(e.set == "nlst501") & (e.diameter >= lo) & (e.diameter < hi)].sort_values(KEY).reset_index(drop=True)
        if base is None: base = e[KEY + ["patient"]]
        assert (e[KEY].values == base[KEY].values).all(); cols.append(e.detected.astype(float).values)
    return np.array(cols), base.patient.astype(str).values
def contrast(X, Y, pats):
    up, inv = np.unique(pats, return_inverse=True); n = np.bincount(inv).astype(float)
    SX = np.array([np.bincount(inv, w) for w in X]); SY = np.array([np.bincount(inv, w) for w in Y])  # seeds x participants: hits
    rng = np.random.RandomState(17); bs = np.empty(B); kx, ky = len(X), len(Y)
    for i in range(B):
        w = np.bincount(rng.randint(len(up), size=len(up)), minlength=len(up)); sx = rng.randint(kx, size=kx); sy = rng.randint(ky, size=ky)
        bs[i] = ((SX[sx].mean(0) - SY[sy].mean(0)) * w).sum() / (n * w).sum()
    return dict(n=int(len(pats)), n_participants=int(len(up)), diff=float(X.mean() - Y.mean()), ci=[float(q) for q in np.percentile(bs, [2.5, 97.5])],
                p=float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))), sens_x=[float(v) for v in X.mean(1)], sens_y=[float(v) for v in Y.mean(1)])
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", default="0,1,2,3,4"); ap.add_argument("--out", default=f"{H}/results/analysis_a4.json"); a = ap.parse_args()
    S = [int(x) for x in a.seeds.split(",")]
    miss = [f"{r}_{d}_s{s}" for d in ("11n", "26n") for r in "ABCDE" for s in S if not os.path.exists(f"{D}/eval/{r}_{d}_s{s}.csv")]
    if miss: sys.exit(f"missing runs: {miss}")
    out = dict(seeds=S, lt6={}, ge6={})
    for d in ("11n", "26n"):
        M = {r: mat(r, d, S, 3, 6) for r in "ABCDE"}; out["lt6"][d] = {f"D-{r}": contrast(M["D"][0], M[r][0], M["D"][1]) for r in "ABCE"}
        X, p = mat("D", d, S, 6, 1e9); Y, _ = mat("A", d, S, 6, 1e9); out["ge6"][d] = {"D-A": contrast(X, Y, p)}
    L = [(d, k) for d in out["lt6"] for k in out["lt6"][d]]; ps = [out["lt6"][d][k]["p"] for d, k in L]; run = 0
    for r, i in enumerate(np.argsort(ps, kind="stable")): run = max(run, min(1, (len(ps) - r) * ps[i])); out["lt6"][L[i][0]][L[i][1]]["p_holm8"] = run
    json.dump(out, open(a.out, "w"), indent=1)
    for d in ("11n", "26n"):
        for k, c in list(out["lt6"][d].items()) + [("D-A >=6", out["ge6"][d]["D-A"])]: print(d, k, f"{100*c['diff']:+.1f} ({100*c['ci'][0]:+.1f} to {100*c['ci'][1]:+.1f})", "p", c["p"], "holm8", c.get("p_holm8"))
