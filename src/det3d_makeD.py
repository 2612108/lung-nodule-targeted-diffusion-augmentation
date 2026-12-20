"""this study A2.2: arm D volumes for the 3D detector. The same 1,000 sites and generated nodules as YOLO arm D, read back from
data/arms/D/images (channels = slices z-2, z, z+2). Inside the feathered insertion disk: z-2, z, z+2 from the generated triplet;
z-1 and z+1 = mean of the generated neighbours. Writes data/vol3d_D/<scan>.npz (copy of the train volume with all its sites)
and data/vol3d_D/inserted.csv (scan, row, col, zi, diameter, zext=min(diameter, 5))."""
import os, numpy as np, pandas as pd
from PIL import Image
D = "/data/paper17/data"; O = f"{D}/vol3d_D"; os.makedirs(O, exist_ok=True)
St = pd.read_csv(f"{D}/arms/sites.csv"); C = pd.read_csv(f"{D}/arms/D_conditions.csv"); St = St.merge(C, on="site")
yy, xx = np.mgrid[0:64, 0:64]; RR = np.sqrt((yy - 31.5) ** 2 + (xx - 31.5) ** 2); rows = []
for scan, g in St.groupby("scan"):
    z = np.load(f"{D}/vol/{scan}.npz"); vol = z["vol"].copy()
    for s in g.itertuples():
        im = np.asarray(Image.open(f"{D}/arms/D/images/synD_{s.site:04d}.png")); r, c, k = s.row, s.col, s.z
        rad = 0.75 * s.diameter / s.spacing + 3; w = np.clip((rad + 1 - RR) / 2, 0, 1)
        win = lambda zz: vol[r - 32:r + 32, c - 32:c + 32, zz].astype(np.float32)
        gen = {o: im[r - 32:r + 32, c - 32:c + 32, j].astype(np.float32) for j, o in enumerate((-2, 0, 2))}
        gen[-1] = (gen[-2] + gen[0]) / 2; gen[1] = (gen[0] + gen[2]) / 2
        for o in (-2, -1, 0, 1, 2):
            vol[r - 32:r + 32, c - 32:c + 32, k + o] = np.round(win(k + o) * (1 - w) + gen[o] * w).clip(0, 255).astype(np.uint8)
        rows.append(dict(scan=scan, row=r, col=c, zi=k, diameter=s.diameter, zext=min(s.diameter, 5.0), site=s.site))
    np.savez_compressed(f"{O}/{scan}.npz", vol=vol, z0=z["z0"], spacing=z["spacing"])
pd.DataFrame(rows).to_csv(f"{O}/inserted.csv", index=False); print("MAKEDDONE", len(rows), St.scan.nunique())
