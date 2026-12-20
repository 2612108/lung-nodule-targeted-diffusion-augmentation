"""Amendment A5 item 5: generator checks -> results/generator_checks_a5.json
(1) AUC of arm B, C, D against the SAME 67 real nodules <6 mm (frozen features, grouped CV as realism_gate.py), 95% CI by bootstrap over participants of the out-of-fold scores.
(2) Memorization: for each inserted nodule, the largest normalized cross-correlation (NCC) with the 834 real training patches (central 16 x 16 px x 3 slices, 8 flips/rotations).
    Reference: real nodules <6 mm against real nodules of other participants. Positive control: arm B (true copies)."""
import sys, os, json, numpy as np, pandas as pd, torch
sys.path.insert(0, "/data/paper17/src"); import realism_gate as G
from PIL import Image
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
H, D = G.H, G.D; St = pd.read_csv(f"{D}/arms/sites.csv"); SC = pd.read_csv(f"{D}/meta/scans.csv").set_index("scan"); torch.set_num_threads(4)
bc = f"{D}/arms/B_conditions.csv"
if not os.path.exists(bc):  # B: diameter recovered from the label box (side = diameter / spacing + 2 px)
    rows = []
    for s in St.itertuples():
        w = float(open(f"{D}/arms/B/labels/synB_{s.site:04d}.txt").read().split()[3]); W = Image.open(f"{D}/arms/B/images/synB_{s.site:04d}.png").size[0]; rows.append(dict(site=s.site, type=-1, diameter=(w * W - 2) * s.spacing))
    pd.DataFrame(rows).to_csv(bc, index=False)
Z = np.load(f"{D}/realism_feats.npz"); N = pd.read_csv(f"{D}/meta/nodules.csv"); N = N[(N.split == "train") & (N.ref == True)]
order = pd.concat([g for _, g in N.groupby("scan")]); assert len(order) == len(Z["Fr"]); small = ((order.diameter >= 3) & (order.diameter < 6)).values
ff = f"{D}/realism_feats_B.npy"
if not os.path.exists(ff): X, _ = G.syn_items("B"); np.save(ff, G.fmcib(X)); del X
host = [SC.patient[k] for k, g in St.groupby("scan") for _ in range(len(g))]
Fr = Z["Fr"][small]; pr = order.patient.values[small]; out = dict(auc={}, ncc={})
for arm, Fs in (("B", np.load(ff)), ("C", Z["Fc"]), ("D", Z["Fd"])):
    X = np.r_[Fr, Fs]; y = np.r_[np.zeros(len(Fr)), np.ones(len(Fs))]; g = np.r_[pr, host]; p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g): sc = StandardScaler().fit(X[tr]); p[te] = LogisticRegression(C=.01, max_iter=5000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
    up, inv = np.unique(g, return_inverse=True); ix = [np.where(inv == i)[0] for i in range(len(up))]; r = np.random.RandomState(17); bs = []
    while len(bs) < 2000:
        j = np.concatenate([ix[k] for k in r.randint(len(up), size=len(up))])
        if 0 < y[j].sum() < len(j): bs.append(roc_auc_score(y[j], p[j]))
    out["auc"][arm] = dict(auc=float(roc_auc_score(y, p)), ci=[float(q) for q in np.percentile(bs, [2.5, 97.5])]); print(arm, out["auc"][arm], flush=True)
def norm(a): a = a.reshape(len(a), -1).astype(np.float32); a -= a.mean(1, keepdims=True); return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)
P = np.load(f"{D}/diff/patches_train.npz"); print({k: P[k].shape for k in P.files}); key = [k for k in P.files if P[k].ndim == 4][0]; A = P[key].astype(np.float32); ids = [str(i) for i in P["ids"]]; assert A.shape[1] == 3
pat = np.array([SC.patient[i.split("|")[0]] for i in ids]); C = A[:, :, 24:40, 24:40]; aug = [np.rot90(C[:, :, :, ::f], k, (2, 3)) for f in (1, -1) for k in range(4)]; bank = np.stack([norm(np.ascontiguousarray(a)) for a in aug])
def best(Q, excl=None):
    q = norm(Q); s = np.max([q @ b.T for b in bank], 0)
    if excl is not None: s[excl[:, None] == pat[None]] = -1
    return s.max(1)
for arm in "BCD":
    Q = np.array([np.asarray(Image.open(f"{D}/arms/{arm}/images/syn{arm}_{s.site:04d}.png")).astype(np.float32)[s.row - 8:s.row + 8, s.col - 8:s.col + 8].transpose(2, 0, 1) for s in St.itertuples()]); m = best(Q); out["ncc"][arm] = [float(q) for q in np.percentile(m, [50, 95, 99, 100])] + [float((m > .95).mean())]
dm = {f"{r.scan}|{r.cluster}": r.diameter for r in N.itertuples()}; sm = np.array([3 <= dm[i] < 6 for i in ids]); m = best(C[sm], pat[sm]); out["ncc"]["real_lt6_vs_other_participants"] = [float(q) for q in np.percentile(m, [50, 95, 99, 100])] + [float((m > .95).mean())]
out["ncc_columns"] = ["median", "p95", "p99", "max", "share>0.95"]; json.dump(out, open(f"{H}/results/generator_checks_a5.json", "w"), indent=1); print(json.dumps(out["ncc"], indent=1))
