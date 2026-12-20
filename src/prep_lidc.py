"""this study copy of the earlier benchmark data preparation (second workstation, unchanged recipe and split seed 13; changes: paths, and volumes are also saved for
the train split because synthetic nodules are inserted into training scans).
Original: earlier benchmark (protocol v1, section 2-3). For every LIDC-IDRI scan with slice thickness <= 2.5 mm:
- volume (HU) resampled along z to 1 mm (linear), lung window -1000..400 -> uint8;
- reference nodules = clusters with >= 3 readers and mean diameter >= 3 mm (type from median texture: 1-2 nonsolid, 3-4 part-solid,
  5 solid); 'irrelevant' = other clusters (1-2 readers or < 3 mm);
- per 1-mm slice, a box per reference nodule = union of reader contour points on original slices within half a slice thickness;
- participant-level split (seed 13): 70 / 10 / 20.
Writes data/yolo/{images,labels}/{train,val}/*.png|txt (2.5D RGB = z-2, z, z+2 mm; nodule slices + equal number of random empty slices),
data/vol/<scan>.npz (uint8 volume, val + test only, for whole-volume inference), data/meta/nodules.csv, data/meta/scans.csv (local only,
git-ignored). usage: ~/paper_fm/venv/bin/python src/prep_lidc.py"""
import os, sys, json, numpy as np, pandas as pd
np.int = int; np.float = float; np.bool = bool  # pylidc 0.2.3 uses removed numpy aliases (local shim)
import configparser; configparser.SafeConfigParser = configparser.ConfigParser  # removed in Python 3.12; pylidc reads ~/.pylidcrc (unchanged)
import pylidc as pl
_PS = sys.modules["pylidc.Scan"]  # the module (pylidc.Scan attribute is the class)
_PS._get_dicom_file_path_from_config_file = lambda: "/data/lidc_idri"  # same root as ~/.pylidcrc dicom_dir (file not edited)
from scipy.ndimage import zoom
from PIL import Image
H = "/data/paper17"; D = f"{H}/data"; RNG = np.random.RandomState(13)
for d in ("yolo/images/train", "yolo/images/val", "yolo/labels/train", "yolo/labels/val", "vol", "meta"): os.makedirs(f"{D}/{d}", exist_ok=True)
scans = [s for s in pl.query(pl.Scan).all() if s.slice_thickness <= 2.5]
LIMIT = int(os.environ.get("LIMIT", "0"))
pats = np.array(sorted(set(s.patient_id for s in scans))); RNG.shuffle(pats); n = len(pats)
split = {p: ("train" if i < 0.7 * n else "val" if i < 0.8 * n else "test") for i, p in enumerate(pats)}
def win(v): return np.clip((v + 1000.0) / 1400.0 * 255.0, 0, 255).astype(np.uint8)
def save_img(vol, z, path):
    ch = [vol[:, :, int(np.clip(z + o, 0, vol.shape[2] - 1))] for o in (-2, 0, 2)]
    im = np.stack(ch, -1); Image.fromarray(im).save(path)
nod_rows, scan_rows = [], []
done = set(pd.read_csv(f"{D}/meta/scans.csv").scan) if os.path.exists(f"{D}/meta/scans.csv") else set()
for si, s in enumerate(scans):
    if LIMIT and si >= LIMIT: break
    if s.series_instance_uid in done: continue
    try:
        v = s.to_volume(verbose=False).astype(np.float32)
    except Exception as e:
        print("skip", s.patient_id, repr(e)[:80], flush=True); continue
    zs = np.asarray(s.slice_zvals, float); order = np.argsort(zs); v = v[:, :, order]; zs = zs[order]
    z1 = np.arange(zs[0], zs[-1] + 1e-6, 1.0)  # 1-mm grid
    idx = np.interp(z1, zs, np.arange(len(zs)))
    lo = np.floor(idx).astype(int); hi = np.minimum(lo + 1, len(zs) - 1); w = idx - lo
    vol = win(v[:, :, lo] * (1 - w) + v[:, :, hi] * w); del v
    thk = float(s.slice_thickness); sp = float(s.pixel_spacing); sid = s.series_instance_uid; sp_split = split[s.patient_id]
    boxes = {}  # z1 index -> list of (x0, y0, x1, y1)
    for ci, cl in enumerate(s.cluster_annotations(verbose=False)):
        d = float(np.mean([a.diameter for a in cl])); ref = len(cl) >= 3 and d >= 3
        cen = np.mean([a.centroid for a in cl], 0)  # (row, col, k) in original voxel index
        zc_mm = float(np.mean([np.mean([c.image_z_position for c in a.contours]) for a in cl]))
        tex = float(np.median([a.texture for a in cl])); typ = "nonsolid" if tex <= 2 else "partsolid" if tex <= 4 else "solid"
        nod_rows.append(dict(scan=sid, patient=s.patient_id, split=sp_split, cluster=ci, n_readers=len(cl), ref=bool(ref), diameter=d,
                             type=typ, texture=tex, malignancy=float(np.median([a.malignancy for a in cl])),
                             row=float(cen[0]), col=float(cen[1]), z_mm=zc_mm, spacing=sp))
        if not ref: continue
        pts = []
        for a in cl:
            for c in a.contours:
                m = c.to_matrix(include_k=False)  # (row, col) pairs
                pts.append((float(c.image_z_position), m[:, 0].min(), m[:, 1].min(), m[:, 0].max(), m[:, 1].max()))
        P = np.array(pts)
        for zi, zz in enumerate(z1):
            sel = np.abs(P[:, 0] - zz) <= thk / 2
            if sel.any():
                r0, c0, r1, c1 = P[sel, 1].min(), P[sel, 2].min(), P[sel, 3].max(), P[sel, 4].max()
                boxes.setdefault(zi, []).append((c0, r0, c1 + 1, r1 + 1))
    H_, W_ = vol.shape[:2]
    if sp_split in ("train", "val"):
        pos = sorted(boxes); neg_pool = [z for z in range(2, len(z1) - 2) if z not in boxes and all(abs(z - p) > 3 for p in pos)]
        neg = list(RNG.choice(neg_pool, min(len(pos), len(neg_pool)), replace=False)) if neg_pool else []
        for z in pos + neg:
            name = f"{s.patient_id}_{sid[-8:]}_{z:04d}"; save_img(vol, z, f"{D}/yolo/images/{sp_split}/{name}.png")
            with open(f"{D}/yolo/labels/{sp_split}/{name}.txt", "w") as f:
                for (x0, y0, x1, y1) in boxes.get(z, []):
                    f.write(f"0 {(x0 + x1) / 2 / W_:.6f} {(y0 + y1) / 2 / H_:.6f} {(x1 - x0) / W_:.6f} {(y1 - y0) / H_:.6f}\n")
    if True:  # this study: all splits
        np.savez_compressed(f"{D}/vol/{sid}.npz", vol=vol, z0=z1[0], spacing=sp)
    scan_rows.append(dict(scan=sid, patient=s.patient_id, split=sp_split, n_slices_1mm=len(z1), z0=float(z1[0]), spacing=sp, thickness=thk,
                          n_pos_slices=len(boxes)))
    if si % 25 == 0:
        pd.DataFrame(nod_rows).to_csv(f"{D}/meta/nodules_part.csv", mode="a", header=not os.path.exists(f"{D}/meta/nodules_part.csv"), index=False); nod_rows = []
        pd.DataFrame(scan_rows).to_csv(f"{D}/meta/scans.csv", mode="a", header=not os.path.exists(f"{D}/meta/scans.csv"), index=False); scan_rows = []
        print(si, "/", len(scans), flush=True)
pd.DataFrame(nod_rows).to_csv(f"{D}/meta/nodules_part.csv", mode="a", header=not os.path.exists(f"{D}/meta/nodules_part.csv"), index=False)
pd.DataFrame(scan_rows).to_csv(f"{D}/meta/scans.csv", mode="a", header=not os.path.exists(f"{D}/meta/scans.csv"), index=False)
N = pd.read_csv(f"{D}/meta/nodules_part.csv"); N.to_csv(f"{D}/meta/nodules.csv", index=False)
R = N[N.ref]; out = {sp: dict(scans=int((pd.read_csv(f"{D}/meta/scans.csv").split == sp).sum()), ref_nodules=int((R.split == sp).sum()),
                         by_type=R[R.split == sp].type.value_counts().to_dict()) for sp in ("train", "val", "test")}
os.makedirs(f"{H}/results", exist_ok=True); json.dump(out, open(f"{H}/results/split_counts.json", "w"), indent=1); print(json.dumps(out, indent=1))
