"""this study realism gate (Protocol section 3; run late, see deviation note D1). Report only, never used for tuning.
Patches: 64^3 at 1 mm (in-plane resampled from native spacing), built the same way for real and synthetic nodules:
  slices z-2, z, z+2 from the 2.5D triplet; z-1, z+1 = mean of neighbours inside the insertion disk; other slices = the volume.
  Real: LIDC TRAIN reference nodules (triplet = real slices). Synthetic: arm C and arm D images (triplet = generated slices).
Features: frozen FMCIB trunk (4096-d), as in a previous project. Metrics per comparison (real stratum vs synthetic arm):
  - Frechet distance on PCA-32 features (fit on real + synthetic), with a real-vs-real reference (two halves split by participant);
  - real-vs-synthetic logistic regression AUC, 5-fold grouped by participant (host participant for synthetic nodules).
Comparisons: D vs real 3 to <6 mm; C vs all real; B is real tissue and is not tested.
Writes results/realism_gate.json."""
import os, json, numpy as np, pandas as pd, torch
from PIL import Image
from scipy.ndimage import zoom
from scipy.linalg import sqrtm
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from monai.networks.nets import resnet50 as resnet50_monai
torch.set_num_threads(3); H = "/data/paper17"; D = f"{H}/data"
yy, xx = np.mgrid[0:64, 0:64]; RR = np.sqrt((yy - 31.5) ** 2 + (xx - 31.5) ** 2)
def patch(vol, r, c, k, sp, trip, diam):
    """vol uint8 [row,col,z]; trip: dict o->64x64 float (native px) for o in -2,0,2 or None (use volume)."""
    h = int(np.ceil(32 / sp)) + 2; v = np.pad(vol, ((h, h), (h, h), (34, 34)))[r:r + 2 * h, c:c + 2 * h, k:k + 68].astype(np.float32)
    zc = 34  # index of slice k inside v
    if trip is not None:
        rad = 0.75 * diam / sp + 3; w = np.clip((rad + 1 - RR) / 2, 0, 1); g = dict(trip); g[-1] = (g[-2] + g[0]) / 2; g[1] = (g[0] + g[2]) / 2
        for o in (-2, -1, 0, 1, 2):
            sl = v[h - 32:h + 32, h - 32:h + 32, zc + o]; v[h - 32:h + 32, h - 32:h + 32, zc + o] = sl * (1 - w) + g[o] * w
    v = zoom(v, (sp, sp, 1), order=1); m = v.shape[0] // 2
    return v[m - 32:m + 32, m - 32:m + 32, zc - 32:zc + 32] / 255.0
def real_items():
    N = pd.read_csv(f"{D}/meta/nodules.csv"); S = pd.read_csv(f"{D}/meta/scans.csv").set_index("scan")
    N = N[(N.split == "train") & (N.ref == True)]; X, info = [], []
    for scan, g in N.groupby("scan"):
        z = np.load(f"{D}/vol/{scan}.npz"); vol = z["vol"]; z0 = float(z["z0"]); sp = float(z["spacing"])
        for x in g.itertuples():
            r, c, k = int(round(x.row)), int(round(x.col)), int(round(x.z_mm - z0))
            trip = {o: np.pad(vol, ((32, 32), (32, 32), (0, 0)))[r:r + 64, c:c + 64, int(np.clip(k + o, 0, vol.shape[2] - 1))].astype(np.float32) for o in (-2, 0, 2)}
            X.append(patch(vol, r, c, k, sp, trip, x.diameter)); info.append(dict(kind="real", patient=x.patient, diameter=x.diameter))
    return X, info
def syn_items(arm):
    St = pd.read_csv(f"{D}/arms/sites.csv").merge(pd.read_csv(f"{D}/arms/{arm}_conditions.csv"), on="site")
    P = pd.read_csv(f"{D}/meta/scans.csv").set_index("scan").patient; X, info = [], []
    for scan, g in St.groupby("scan"):
        z = np.load(f"{D}/vol/{scan}.npz"); vol = z["vol"]; sp = float(z["spacing"])
        for s in g.itertuples():
            im = np.asarray(Image.open(f"{D}/arms/{arm}/images/syn{arm}_{s.site:04d}.png")).astype(np.float32)
            trip = {o: im[s.row - 32:s.row + 32, s.col - 32:s.col + 32, j] for j, o in enumerate((-2, 0, 2))}
            X.append(patch(vol, s.row, s.col, s.z, sp, trip, s.diameter)); info.append(dict(kind=arm, patient=P[scan], diameter=s.diameter))
    return X, info
@torch.no_grad()
def fmcib(X):
    m = resnet50_monai(pretrained=False, n_input_channels=1, widen_factor=2, conv1_t_stride=2, feed_forward=False)
    ck = torch.load("/data/weights/fmcib.torch", map_location="cpu")
    sd = ck["trunk_state_dict"] if "trunk_state_dict" in ck else {k.replace("model.backbone.", ""): v for k, v in ck["state_dict"].items()}
    m.load_state_dict(sd, strict=False); m.eval(); F = []
    for i in range(0, len(X), 8):
        x = torch.tensor(np.stack(X[i:i + 8]), dtype=torch.float32)  # [b,row,col,z] in [0,1] of the -1000..400 window
        hu = x[:, 7:57, 7:57, 7:57] * 1400 - 1000
        F.append(m(((hu + 1024) / 4096).clamp(0, 1).permute(0, 3, 2, 1)[:, None]).numpy())  # (row,col,z)->(z,col,row) as a previous project (z,y,x)->(x,y,z)
    return np.concatenate(F)
def frechet(a, b):
    m1, m2 = a.mean(0), b.mean(0); c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False); s = sqrtm(c1 @ c2).real
    return float(((m1 - m2) ** 2).sum() + np.trace(c1 + c2 - 2 * s))
def compare(Fr, Ir, Fs, Is, seed=0):
    Z = PCA(32, random_state=seed).fit_transform(StandardScaler().fit_transform(np.r_[Fr, Fs])); zr, zs = Z[:len(Fr)], Z[len(Fr):]
    pats = np.array([i["patient"] for i in Ir]); up = np.unique(pats); rng = np.random.RandomState(seed); half = set(rng.choice(up, len(up) // 2, replace=False))
    msk = np.array([p in half for p in pats]); ref = frechet(zr[msk], zr[~msk])
    X = np.r_[Fr, Fs]; y = np.r_[np.zeros(len(Fr)), np.ones(len(Fs))]; g = np.array([i["patient"] for i in Ir + Is]); p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
        p[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return dict(n_real=len(Fr), n_syn=len(Fs), frechet_pca32=frechet(zr, zs), frechet_real_halves=ref, auc_real_vs_syn=float(roc_auc_score(y, p)))
if __name__ == "__main__":
    Xr, Ir = real_items(); Xc, Ic = syn_items("C"); Xd, Id = syn_items("D"); print("patches", len(Xr), len(Xc), len(Xd), flush=True)
    F = fmcib(Xr + Xc + Xd); Fr, Fc, Fd = F[:len(Xr)], F[len(Xr):len(Xr) + len(Xc)], F[len(Xr) + len(Xc):]
    np.savez_compressed(f"{D}/realism_feats.npz", Fr=Fr, Fc=Fc, Fd=Fd)
    small = np.array([3 <= i["diameter"] < 6 for i in Ir])
    out = dict(D_vs_real_lt6=compare(Fr[small], [i for i, s in zip(Ir, small) if s], Fd, Id),
               C_vs_real_all=compare(Fr, Ir, Fc, Ic))
    json.dump(out, open(f"{H}/results/realism_gate.json", "w"), indent=1); print(json.dumps(out, indent=1)); print("GATEDONE")
