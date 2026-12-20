"""Amendment A5 addendum (items 6-9) -> results/analysis_a5b.json"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import t as T
from scipy import ndimage
from PIL import Image
sys.path.insert(0, "/data/paper17/src")
from evaluate import match, FPS
H = "/data/paper17"; D = f"{H}/data"; B = 2000; ARMS = "ABCDE"; CON = [("D", "A"), ("D", "B"), ("D", "C"), ("D", "E"), ("B", "A"), ("E", "A")]; DET = ("11n", "26n"); R = {}
ids = sorted(set(pd.read_csv(f"{D}/meta/nlst501_scans.csv").query("ok").series.astype(str))); ix = {k: i for i, k in enumerate(ids)}
GR = {"lt6": (3, 6), "45_6": (4.5, 6), "ge6": (6, 1e9)}
def load(a, d, s):
    C, Rf, n = match("nlst501", f"{a}_{d}", s); fp = C[C.hit < 0].sort_values("score", ascending=False, kind="stable"); best = C[C.hit >= 0].groupby("hit").score.max().reindex(Rf.index).fillna(-1)
    return fp.score.values, fp.scan.astype(str).map(ix).values, {g: (best[(Rf.diameter >= lo) & (Rf.diameter < hi)].values, Rf.scan[(Rf.diameter >= lo) & (Rf.diameter < hi)].astype(str).map(ix).values) for g, (lo, hi) in GR.items()}
def sens(run, w):
    fs, fi, gr = run; c = np.cumsum(w[fi]); thr = []
    for f in FPS: k = np.searchsorted(c, np.floor(f * w.sum()), side="right"); thr.append(fs[k] if k < len(fs) else 0.0)
    thr = np.array(thr); return np.array([((b[:, None] > thr) * w[i][:, None]).sum(0) / w[i].sum() for b, i in gr.values()])  # group x fps
def holm(ps):
    run = 0; out = [0] * len(ps)
    for r, i in enumerate(np.argsort(ps, kind="stable")): run = max(run, min(1, (len(ps) - r) * ps[i])); out[i] = run
    return out
for d in DET:
    runs = {a: [load(a, d, s) for s in range(5)] for a in ARMS}; P = {a: np.array([sens(r, np.ones(492)) for r in runs[a]]) for a in ARMS}; r = np.random.RandomState(17); bt, bp = [], []
    for _ in range(B):
        w = np.bincount(r.randint(492, size=492), minlength=492).astype(float); Q = {a: np.array([sens(x, w) for x in runs[a]]) for a in ARMS}
        bp.append({a: Q[a].mean(0) for a in ARMS}); bt.append({a: Q[a][r.randint(5, size=5)].mean(0) for a in ARMS})
    for m, fn in (("matched1", lambda z: z[..., 3]), ("cpm", lambda z: z.mean(-1)), ("at1_8", lambda z: z[..., 0])):
        for gi, g in enumerate(GR):
            o = R.setdefault(f"{m}_{g}", {}).setdefault(d, {"means": {a: float(fn(P[a])[:, gi].mean()) for a in ARMS}})
            for x, y in CON:
                X, Y = fn(P[x])[:, gi], fn(P[y])[:, gi]; diff = X.mean() - Y.mean(); z = np.array([fn(b[x])[gi] - fn(b[y])[gi] for b in bt]); v = np.var([fn(b[x])[gi] - fn(b[y])[gi] for b in bp], ddof=1); vx, vy = X.var(ddof=1) / 5, Y.var(ddof=1) / 5; V = v + vx + vy
                df = V ** 2 / (vx ** 2 / 4 + vy ** 2 / 4 + v ** 2 / 491); q = T.ppf(.975, df) * V ** .5
                o[f"{x}-{y}"] = dict(diff=float(diff), ci=[float(u) for u in np.percentile(z, [2.5, 97.5])], t=dict(ci=[float(diff - q), float(diff + q)], p=float(2 * T.sf(abs(diff) / V ** .5, df)), df=float(df)))
for m in ("matched1_lt6", "cpm_lt6"):
    L = [(d, f"D-{y}") for d in DET for y in "ABCE"]
    for (d, k), h in zip(L, holm([R[m][d][k]["t"]["p"] for d, k in L])): R[m][d][k]["t"]["p_holm8"] = h
g = lambda c: f"{100*c['diff']:+.1f} b({100*c['ci'][0]:+.1f},{100*c['ci'][1]:+.1f}) t({100*c['t']['ci'][0]:+.1f},{100*c['t']['ci'][1]:+.1f}) p{c['t']['p']:.4f} h{c['t'].get('p_holm8',-1):.3f}"
for k, v in R.items():
    for d in DET: print("##", k, d, {a: round(100 * u, 1) for a, u in v[d]["means"].items()}); [print("  ", n, g(c)) for n, c in v[d].items() if n != "means"]
# item 9: diameters
yy, xx = np.mgrid[0:64, 0:64]; RR = np.hypot(yy - 31.5, xx - 31.5)
def meas(p, sp, diam):  # central slice; background = median of a ring outside the nodule; component above the half level that is nearest the center
    p = ndimage.gaussian_filter(p.astype(float), .5); rad = diam / 2 / sp; ring = p[(RR > rad + 3) & (RR < rad + 8)]; bg = np.median(ring); pk = np.percentile(p[RR <= max(rad * .6, 1.5)], 90)
    if pk - bg < 10: return np.nan
    lab, n = ndimage.label((p > (pk + bg) / 2) & (RR < 2 * rad + 4)); c = lab[RR <= max(rad * .6, 1.5)]; c = c[c > 0]
    if not len(c): return np.nan
    return 2 * np.sqrt((lab == np.bincount(c).argmax()).sum() / np.pi) * sp
St = pd.read_csv(f"{D}/arms/sites.csv"); Pz = np.load(f"{D}/diff/patches_train.npz"); dd = Pz["diam"]; s = (dd >= 3) & (dd < 6); print(Pz["x"].dtype, Pz["x"].min(), Pz["x"].max())
xr = Pz["x"].astype(float); xr = xr if xr.max() > 2 else (xr + (1 if xr.min() < 0 else 0)) * (127.5 if xr.min() < 0 else 255)
out = {"real_lt6": (dd[s], np.array([meas(a[1], sp, q) for a, sp, q in zip(xr[s], Pz["spacing"][s], dd[s])]))}; out["real_all"] = (dd, np.array([meas(a[1], sp, q) for a, sp, q in zip(xr, Pz["spacing"], dd)]))
for arm in "BCD":
    C = pd.read_csv(f"{D}/arms/{arm}_conditions.csv").diameter.values; m = []
    for x, q in zip(St.itertuples(), C): im = np.asarray(Image.open(f"{D}/arms/{arm}/images/syn{arm}_{x.site:04d}.png"))[:, :, 1]; m.append(meas(im[x.row - 32:x.row + 32, x.col - 32:x.col + 32], x.spacing, q))
    out[arm] = (C, np.array(m))
R["diameter"] = {k: dict(requested=[float(v) for v in np.percentile(a, [0, 25, 50, 75, 100])], measured=[float(v) for v in np.nanpercentile(b, [2.5, 25, 50, 75, 97.5])], failed=float(np.isnan(b).mean()), r=float(pd.Series(a).corr(pd.Series(b), method="spearman"))) for k, (a, b) in out.items()}; print(json.dumps(R["diameter"], indent=1))
json.dump(R, open(f"{H}/results/analysis_a5b.json", "w"), indent=1)
