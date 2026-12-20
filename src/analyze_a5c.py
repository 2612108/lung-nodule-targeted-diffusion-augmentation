"""Amendment A5 addendum 2 (items 10, 11) -> results/analysis_a5c.json"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import t as T
sys.path.insert(0, "/data/paper17/src"); import evaluate as E
H = "/data/paper17"; D = f"{H}/data"; ids = sorted(set(pd.read_csv(f"{D}/meta/nlst501_scans.csv").query("ok").series.astype(str))); ix = {k: i for i, k in enumerate(ids)}
N = pd.read_csv(f"{D}/meta/nlst501_refs.csv"); print(N.n_readers.value_counts().to_dict(), N[N.ref].n_readers.min()); orig = E.refs_for
def setmin(k):
    def f(s):
        if s != "nlst501": return orig(s)
        R = orig(s); R["ref"] = R.ref.values & (N.n_readers.values >= k); return R
    E.refs_for = f
def load(a, d, s):
    C, R, n = E.match("nlst501", f"{a}_{d}", s); fp = C[C.hit < 0].sort_values("score", ascending=False, kind="stable"); b = C[C.hit >= 0].groupby("hit").score.max().reindex(R.index).fillna(-1); m = ((R.diameter >= 3) & (R.diameter < 6)).values
    return fp.score.values, fp.scan.astype(str).map(ix).values, b.values[m], R.scan.astype(str).map(ix).values[m], json.load(open(f"{H}/results/eval_{a}_{d}_s{s}.json"))["threshold_1fp_val"]
def sens(r, w):
    fs, fi, b, i, th = r; k = np.searchsorted(np.cumsum(w[fi]), np.floor(w.sum()), side="right"); m = fs[k] if k < len(fs) else 0.0
    return np.array([((b > q) * w[i]).sum() / w[i].sum() for q in (th, m)])
out = {}
for k in (2, 3):
    setmin(k); o = out.setdefault(f"readers{k}", {})
    for d in ("11n", "26n"):
        runs = {a: [load(a, d, s) for s in range(5)] for a in "ABCDE"}; o["n"] = len(runs["A"][0][2]); P = {a: np.array([sens(r, np.ones(492)) for r in runs[a]]) for a in "ABCDE"}; rg = np.random.RandomState(17)
        bp = [{a: np.mean([sens(r, w) for r in runs[a]], 0) for a in "ABCDE"} for w in (np.bincount(rg.randint(492, size=492), minlength=492).astype(float) for _ in range(2000))]
        for mi, m in enumerate(("fixed", "matched")):
            for x, y in (("D", "A"), ("D", "B"), ("D", "C"), ("D", "E"), ("B", "A"), ("E", "A")):
                X, Y = P[x][:, mi], P[y][:, mi]; v = np.var([b[x][mi] - b[y][mi] for b in bp], ddof=1); vx, vy = X.var(ddof=1) / 5, Y.var(ddof=1) / 5; V = v + vx + vy; df = V**2 / (vx**2 / 4 + vy**2 / 4 + v**2 / 491); df_ = float(df); q = T.ppf(.975, df) * V**.5; e = X.mean() - Y.mean()
                c = o.setdefault(m, {}).setdefault(d, {})[f"{x}-{y}"] = dict(diff=float(e), ci=[float(e - q), float(e + q)], df=df_, mdd80=float((T.ppf(.975, df) + T.ppf(.8, df)) * V**.5)); print(k, o["n"], d, m, x, y, *(f"{100*u:+.1f}" for u in (e, e - q, e + q)), f"df {df:.1f} mdd {100*c['mdd80']:.1f}")
json.dump(out, open(f"{H}/results/analysis_a5c.json", "w"), indent=1)
