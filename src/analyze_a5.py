"""Amendment A5: post hoc analyses from stored outputs -> results/analysis_a5.json"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import t as T
sys.path.insert(0, "/data/paper17/src")
from evaluate import match, FPS
H = "/data/paper17"; B = 2000; DET = ("11n", "26n"); ARMS = "ABCDE"; CON = [("D", "A"), ("D", "B"), ("D", "C"), ("D", "E"), ("B", "A"), ("E", "A")]
KEY = ["scan", "row", "col", "z_mm"]
def ev(a, d, s, st, sel):
    e = pd.read_csv(f"{H}/data/eval/{a}_{d}_s{s}.csv"); e = e[e.set == st]; return e[sel(e)].sort_values(KEY).reset_index(drop=True)
def hits(a, d, seeds, st, sel):
    E = [ev(a, d, s, st, sel) for s in seeds]; assert all((e[KEY].values == E[0][KEY].values).all() for e in E); return np.array([e.detected.values.astype(float) for e in E]), E[0].patient.astype(str).values
def summ(diff, bs): return dict(diff=float(diff), ci=[float(q) for q in np.percentile(bs, [2.5, 97.5])], p=float(min(1, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))))
def contrast(X, Y, pats, two=True):
    up, inv = np.unique(pats, return_inverse=True); n = np.bincount(inv).astype(float); SX = np.array([np.bincount(inv, w) for w in X]); SY = np.array([np.bincount(inv, w) for w in Y])
    r = np.random.RandomState(17); bs = np.empty(B); part = np.empty(B); kx, ky = len(X), len(Y)
    for i in range(B):
        w = np.bincount(r.randint(len(up), size=len(up)), minlength=len(up)); sx = r.randint(kx, size=kx); sy = r.randint(ky, size=ky)
        bs[i] = ((SX[sx].mean(0) - SY[sy].mean(0)) * w).sum() / (n * w).sum(); part[i] = ((SX.mean(0) - SY.mean(0)) * w).sum() / (n * w).sum()
    diff = X.mean() - Y.mean(); o = summ(diff, bs if two else part); o["n"] = len(pats)
    vx, vy, vp = X.mean(1).var(ddof=1) / kx, Y.mean(1).var(ddof=1) / ky, part.var(ddof=1); V = vx + vy + vp
    df = V ** 2 / (vx ** 2 / (kx - 1) + vy ** 2 / (ky - 1) + vp ** 2 / (len(up) - 1)); q = T.ppf(.975, df) * V ** .5
    o["t"] = dict(df=float(df), ci=[float(diff - q), float(diff + q)], p=float(2 * T.sf(abs(diff) / V ** .5, df))); return o
def holm(ps):
    run = 0; out = [0] * len(ps)
    for r, i in enumerate(np.argsort(ps, kind="stable")): run = max(run, min(1, (len(ps) - r) * ps[i])); out[i] = run
    return out
LT6 = lambda e: (e.diameter >= 3) & (e.diameter < 6); R = {}
S5 = range(5)
for name, st, sel, cons in (("fixed_lt6", "nlst501", LT6, CON), ("fixed_45_6", "nlst501", lambda e: (e.diameter >= 4.5) & (e.diameter < 6), CON), ("fixed_ge6", "nlst501", lambda e: e.diameter >= 6, CON),
                            ("solid", "nlst501", lambda e: e.type == "solid", [("D", "A")]), ("lidc_lt6", "lidc_test", LT6, CON)):
    R[name] = {}
    for d in DET:
        M = {a: hits(a, d, S5, st, sel) for a in ARMS}; R[name][d] = {f"{x}-{y}": contrast(M[x][0], M[y][0], M[x][1]) for x, y in cons}; R[name][d]["means"] = {a: float(M[a][0].mean()) for a in ARMS}
L = [(d, k) for d in DET for k in ("D-A", "D-B", "D-C", "D-E")]
for (d, k), h in zip(L, holm([R["fixed_lt6"][d][k]["t"]["p"] for d, k in L])): R["fixed_lt6"][d][k]["t"]["p_holm8"] = h
R["two_by_two"] = {d: {f"{n}seeds_{'two' if tw else 'part'}": contrast(hits("D", d, range(n), "nlst501", LT6)[0], *hits("A", d, range(n), "nlst501", LT6), two=tw) for n in (3, 5) for tw in (False, True)} for d in DET}
# matched FP rate: thresholds recomputed in every resample of the 492 scans
scans = sorted(pd.read_csv(f"{H}/data/meta/nlst501_scans.csv").query("ok").iloc[:, 0].astype(str)) if False else None
def load(a, d, s):
    C, Rf, n = match("nlst501", f"{a}_{d}", s); C = C.copy(); ids = sorted(set(pd.read_csv(f"{H}/data/meta/nlst501_scans.csv").query("ok").series.astype(str))); ix = {k: i for i, k in enumerate(ids)}; assert n == len(ids) == 492
    fp = C[C.hit < 0].sort_values("score", ascending=False, kind="stable"); best = C[C.hit >= 0].groupby("hit").score.max().reindex(Rf.index).fillna(-1); lt = (Rf.diameter >= 3) & (Rf.diameter < 6)
    return fp.score.values, fp.scan.astype(str).map(ix).values, best[lt].values, Rf.scan[lt].astype(str).map(ix).values
def sens(run, w):  # sensitivity at each FPS with scan weights w; strict > threshold as in evaluate.froc
    fs, fi, bs_, bi = run; c = np.cumsum(w[fi]); N = w.sum(); out = []
    for f in FPS:
        k = np.searchsorted(c, np.floor(f * N), side="right"); thr = fs[k] if k < len(fs) else 0.0; out.append(((bs_ > thr) * w[bi]).sum() / w[bi].sum())
    return np.array(out)
X = json.load(open(f"{H}/results/explore_a4.json"))["runs"]; R["matched1"] = {}; R["cpm_lt6"] = {}
for d in DET:
    runs = {a: [load(a, d, s) for s in S5] for a in ARMS}; one = np.ones(492); P = {a: np.array([sens(r, one) for r in runs[a]]) for a in ARMS}
    for a in ARMS: assert np.allclose(P[a], X[f"{a}_{d}"]["small"]), (a, d)
    r = np.random.RandomState(17); bs = {k: {f"{x}-{y}": [] for x, y in CON} for k in ("m", "c")}
    for i in range(B):
        w = np.bincount(r.randint(492, size=492), minlength=492).astype(float); Q = {a: np.mean([sens(runs[a][j], w) for j in r.randint(5, size=5)], 0) for a in ARMS}
        for x, y in CON: z = Q[x] - Q[y]; bs["m"][f"{x}-{y}"].append(z[3]); bs["c"][f"{x}-{y}"].append(z.mean())
    R["matched1"][d] = {f"{x}-{y}": summ((P[x] - P[y])[:, 3].mean(), np.array(bs["m"][f"{x}-{y}"])) for x, y in CON}; R["cpm_lt6"][d] = {f"{x}-{y}": summ((P[x] - P[y]).mean(), np.array(bs["c"][f"{x}-{y}"])) for x, y in CON}
    R["matched1"][d]["means"] = {a: float(P[a][:, 3].mean()) for a in ARMS}; R["cpm_lt6"][d]["means"] = {a: float(P[a].mean()) for a in ARMS}
json.dump(R, open(f"{H}/results/analysis_a5.json", "w"), indent=1)
g = lambda c: f"{100*c['diff']:+.1f} ({100*c['ci'][0]:+.1f},{100*c['ci'][1]:+.1f}) p{c['p']:.3f}"
for k, v in R.items():
    for d in DET:
        print("##", k, d, {a: round(100 * m, 1) for a, m in v[d].get("means", {}).items()})
        for n, c in v[d].items():
            if n != "means": print("  ", n, g(c), "| t", [round(100 * q, 1) for q in c["t"]["ci"]] + [round(c["t"]["p"], 4), round(c["t"].get("p_holm8", -1), 3)] if "t" in c else "")
