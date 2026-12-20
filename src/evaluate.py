"""this study copy of earlier benchmark evaluation (unchanged; <ver> = <arm>_<version>) (protocol v1 section 4) from candidate files data/cand/<ver>_s<seed>_<set>.csv.
Hit rule: candidate centre within the reference nodule radius (diameter / 2, in mm; LUNA16). One hit per reference nodule (highest score).
Candidates whose centre lies within the radius of an irrelevant finding are discarded (neither hit nor FP).
Per version: FROC (sensitivity at 1/8, 1/4, 1/2, 1, 2, 4, 8 FP/scan), CPM; operating threshold = score giving 1 FP/scan on lidc_val;
per-nodule max score and hit at the operating point (for the miss analyses in analyze.py).
usage: venv/bin/python src/evaluate.py <ver> <seed>     -> data/eval/<ver>_s<seed>.csv (per nodule, local) + results/eval_<ver>_s<seed>.json"""
import os, sys, json, numpy as np, pandas as pd
H = "/data/paper17"; D = f"{H}/data"; FPS = [0.125, 0.25, 0.5, 1, 2, 4, 8]
def refs_for(set_):
    if set_.startswith("lidc"):
        N = pd.read_csv(f"{D}/meta/nodules.csv"); N = N[N.split == set_.split("_")[1]]
        return N[["scan", "patient", "row", "col", "z_mm", "diameter", "type", "ref", "malignancy"]].assign(label=np.nan)
    N = pd.read_csv(f"{D}/meta/nlst501_refs.csv"); return N.rename(columns={"series": "scan", "PatientID": "patient"})[["scan", "patient", "row", "col", "z_mm", "diameter", "type", "ref", "label"]].assign(malignancy=np.nan)
def match(set_, ver, seed):
    C = pd.read_csv(f"{D}/cand/{ver}_s{seed}_{set_}.csv"); R = refs_for(set_).reset_index(drop=True)
    sp = C.groupby("scan").spacing.first().to_dict(); R["sp"] = R.scan.map(sp)
    n_scans = len(pd.read_csv(f"{D}/meta/scans.csv").query("split == @set_.split('_')[1]")) if set_.startswith("lidc") else int(pd.read_csv(f"{D}/meta/nlst501_scans.csv").ok.sum())
    C["hit"] = -1; C["irrelevant"] = False
    for scan, idx in C.groupby("scan").groups.items():
        r = R[R.scan == scan]
        if not len(r): continue
        c = C.loc[idx]; s = r.sp.iloc[0]
        d = np.sqrt(((c.row.values[:, None] - r.row.values[None]) * s) ** 2 + ((c.col.values[:, None] - r.col.values[None]) * s) ** 2
                    + (c.z_mm.values[:, None] - r.z_mm.values[None]) ** 2)
        inside = d <= (r.diameter.values[None] / 2)
        refm = inside & r.ref.values[None]; irr = inside & ~r.ref.values[None]
        hit_idx = np.where(refm.any(1), r.index.values[np.argmax(np.where(refm, -d, -np.inf), 1)], -1)
        C.loc[idx, "hit"] = hit_idx; C.loc[idx, "irrelevant"] = irr.any(1) & ~refm.any(1)
    C = C[~C.irrelevant]
    return C, R[R.ref].copy(), n_scans
def froc(C, R, n_scans):
    s = np.sort(C.score.values)[::-1]; out = {}
    best = C[C.hit >= 0].groupby("hit").score.max()
    fp = C[C.hit < 0].score.values
    for f in FPS:
        k = int(np.floor(f * n_scans)); thr = np.sort(fp)[::-1][k] if k < len(fp) else 0.0
        out[f] = float((best.reindex(R.index).fillna(-1) > thr).mean())
    return out
def thr_at(C, n_scans, fpr=1.0):
    fp = np.sort(C[C.hit < 0].score.values)[::-1]; k = int(np.floor(fpr * n_scans)); return float(fp[k]) if k < len(fp) else 0.0
def main(ver, seed):
    res = {}; per = []
    Cv, Rv, nv = match("lidc_val", ver, seed); thr = thr_at(Cv, nv); res["threshold_1fp_val"] = thr
    for set_ in ("lidc_test", "nlst501"):
        if not os.path.exists(f"{D}/cand/{ver}_s{seed}_{set_}.csv"): continue
        C, R, n = match(set_, ver, seed); f = froc(C, R, n)
        best = C[C.hit >= 0].groupby("hit").score.max().reindex(R.index).fillna(0.0)
        R = R.assign(max_score=best.values, detected=best.values > thr, set=set_, version=ver, seed=seed); per.append(R)
        res[set_] = dict(n_scans=n, n_ref=int(len(R)), froc={str(k): v for k, v in f.items()}, cpm=float(np.mean(list(f.values()))),
                         sens_at_op=float(R.detected.mean()), fp_per_scan_at_op=float((C[C.hit < 0].score > thr).sum() / n),
                         sens_by_type={t: float(g.detected.mean()) for t, g in R.groupby("type")})
    os.makedirs(f"{D}/eval", exist_ok=True); pd.concat(per).to_csv(f"{D}/eval/{ver}_s{seed}.csv", index=False)
    json.dump(res, open(f"{H}/results/eval_{ver}_s{seed}.json", "w"), indent=1); print(json.dumps(res, indent=1))
if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
