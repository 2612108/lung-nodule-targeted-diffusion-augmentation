"""this study arm E (Amendment A2.1): oversampling. Pool = LIDC train 2.5D images within the z-extent of a reference nodule of 3 to <6 mm.
N = 1000 copies drawn with replacement (seed 1705), saved as data/arms/E/{images,labels}/overE_<k>_<name> (hard copies of image and label)."""
import os, shutil, numpy as np, pandas as pd
D = "/data/paper17/data"; rng = np.random.RandomState(1705)
N = pd.read_csv(f"{D}/meta/nodules.csv"); S = pd.read_csv(f"{D}/meta/scans.csv").set_index("scan")
T = N[(N.split == "train") & (N.ref == True) & (N.diameter >= 3) & (N.diameter < 6)]
pool = set()
for _, r in T.iterrows():
    zc = r.z_mm - S.loc[r.scan, "z0"]
    for z in range(int(round(zc - r.diameter / 2)), int(round(zc + r.diameter / 2)) + 1):
        n = f"{r.patient}_{r.scan[-8:]}_{z:04d}"
        if os.path.exists(f"{D}/yolo/images/train/{n}.png"): pool.add(n)
pool = sorted(pool); pick = rng.choice(len(pool), 1000, replace=True)
for k in ("images", "labels"): os.makedirs(f"{D}/arms/E/{k}", exist_ok=True)
for i, j in enumerate(pick):
    n = pool[j]; o = f"overE_{i:04d}_{n}"
    shutil.copy(f"{D}/yolo/images/train/{n}.png", f"{D}/arms/E/images/{o}.png"); shutil.copy(f"{D}/yolo/labels/train/{n}.txt", f"{D}/arms/E/labels/{o}.txt")
print(len(T), "nodules", len(pool), "pool slices", len(set(pick)), "distinct drawn")
