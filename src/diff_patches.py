"""this study: extract 2.5D training patches (z-2, z, z+2 mm; 64x64 px) centred on LIDC TRAIN reference nodules from the prepared
1-mm uint8 volumes. Saves data/diff/patches_train.npz: x (n,3,64,64 uint8), type (0 solid,1 partsolid,2 nonsolid), diam (mm), spacing."""
import numpy as np, pandas as pd, os
H = "/data/paper17"; D = f"{H}/data"; P = 32
N = pd.read_csv(f"{D}/meta/nodules.csv"); S = pd.read_csv(f"{D}/meta/scans.csv").set_index("scan")
N = N[(N.split == "train") & (N.ref == True)]
TY = {"solid": 0, "partsolid": 1, "nonsolid": 2}
X, T, Dm, Sp, ids = [], [], [], [], []
for scan, g in N.groupby("scan"):
    v = np.load(f"{D}/vol/{scan}.npz"); vol, z0 = v["vol"], float(v["z0"])
    for _, r in g.iterrows():
        zi = int(round(r.z_mm - z0)); ri, ci = int(round(r.row)), int(round(r.col))
        if not (2 <= zi < vol.shape[2] - 2 and P <= ri < vol.shape[0] - P and P <= ci < vol.shape[1] - P): continue
        X.append(np.stack([vol[ri - P:ri + P, ci - P:ci + P, zi + o] for o in (-2, 0, 2)])); T.append(TY[r.type]); Dm.append(r.diameter)
        Sp.append(float(S.loc[scan, "spacing"])); ids.append(f"{scan}|{r.cluster}")
os.makedirs(f"{D}/diff", exist_ok=True)
np.savez_compressed(f"{D}/diff/patches_train.npz", x=np.array(X, np.uint8), type=np.array(T), diam=np.array(Dm, np.float32), spacing=np.array(Sp, np.float32), ids=np.array(ids))
print(len(X), np.bincount(T))
