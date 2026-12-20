"""this study copy of the earlier benchmark NLST-501 volume conversion (second workstation prep_nlst501.py, same resampling and window): NIfTI HU -> 1-mm z, lung
window -1000..400 -> uint8 [row, col, z] in data/vol_nlst501/<series>.npz. Reference table is the earlier benchmark nlst501_refs.csv (copied)."""
import os, numpy as np, SimpleITK as sitk
from multiprocessing import Pool
VOL = "/data/nlst501/volumes"; OUT = "/data/paper17/data/vol_nlst501"; os.makedirs(OUT, exist_ok=True)
def win(v): return np.clip((v + 1000.0) / 1400.0 * 255.0, 0, 255).astype(np.uint8)
def one(series):
    out = f"{OUT}/{series}.npz"
    if os.path.exists(out): return 1
    img = sitk.ReadImage(f"{VOL}/{series}.nii.gz"); a = sitk.GetArrayFromImage(img).astype(np.float32)
    nz = a.shape[0]; zs = np.array([img.TransformIndexToPhysicalPoint((0, 0, k))[2] for k in range(nz)])
    o = np.argsort(zs); a = a[o]; zs = zs[o]
    z1 = np.arange(zs[0], zs[-1] + 1e-6, 1.0); idx = np.interp(z1, zs, np.arange(nz))
    lo = np.floor(idx).astype(int); hi = np.minimum(lo + 1, nz - 1); w = (idx - lo)[:, None, None]
    vol = win(a[lo] * (1 - w) + a[hi] * w).transpose(1, 2, 0)
    np.savez_compressed(out, vol=vol, z0=z1[0], spacing=float(img.GetSpacing()[0])); return 1
if __name__ == "__main__":
    S = [l.strip() for l in open("/data/nlst501/meta/nlst501_series_list.txt") if l.strip()]
    with Pool(6) as p: n = sum(p.map(one, S, chunksize=4))
    print("NLSTPREPDONE", n)
