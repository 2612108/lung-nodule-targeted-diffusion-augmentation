"""this study copy of earlier benchmark whole-volume (unchanged; <ver> = <arm>_<version>) inference (protocol v1 section 3). For one trained run (runs/<ver>_s<seed>/weights/best.pt) and one set
(lidc_val, lidc_test, nlst501): every 1-mm slice z of every volume -> 2.5D RGB (z-2, z, z+2) -> YOLO boxes with conf >= 0.01 ->
3D candidates: boxes on consecutive slices are linked when their centres are within max(box radius, 3 mm); candidate centre =
confidence-weighted centroid (row, col, z), score = max confidence, extent = slices spanned.
Writes data/cand/<ver>_s<seed>_<set>.csv (local, git-ignored: contains scan ids).
usage: venv/bin/python src/detect.py <ver> <seed> <set> [--device cpu] [--limit N]"""
import os, sys, argparse, numpy as np, pandas as pd
H = "/data/paper17"; D = f"{H}/data"
def scans_for(set_):
    if set_.startswith("lidc"):
        S = pd.read_csv(f"{D}/meta/scans.csv"); S = S[S.split == set_.split("_")[1]]
        return [(r.scan, f"{D}/vol/{r.scan}.npz") for r in S.itertuples()]
    S = pd.read_csv(f"{D}/meta/nlst501_scans.csv"); S = S[S.ok]
    return [(r.series, f"{D}/vol_nlst501/{r.series}.npz") for r in S.itertuples()]
def link(boxes, sp):
    """boxes: array [z, row, col, r_px, conf]; greedy slice-to-slice linking."""
    if len(boxes) == 0: return []
    boxes = boxes[np.argsort(boxes[:, 0])]; tracks = []; open_ = []
    for z in np.unique(boxes[:, 0]):
        cur = boxes[boxes[:, 0] == z]; new_open = []; used = set()
        for t in open_:
            last = t[-1]
            if z - last[0] > 1: tracks.append(t); continue  # track ended before this slice: keep it (bug fix 10/12)
            d = np.hypot(cur[:, 1] - last[1], cur[:, 2] - last[2]) * sp
            thr = np.maximum(np.maximum(cur[:, 3], last[3]) * sp, 3.0)
            ok = [i for i in np.argsort(d) if d[i] <= thr[i] and i not in used]
            if ok: used.add(ok[0]); t.append(cur[ok[0]]); new_open.append(t)
            else: tracks.append(t)
        for i in range(len(cur)):
            if i not in used: new_open.append([cur[i]])
        open_ = new_open
    tracks += open_
    out = []
    for t in tracks:
        a = np.array(t); w = a[:, 4]
        out.append(dict(row=float((a[:, 1] * w).sum() / w.sum()), col=float((a[:, 2] * w).sum() / w.sum()), zi=float((a[:, 0] * w).sum() / w.sum()),
                        score=float(w.max()), n_slices=len(a), r_px=float(a[:, 3].max())))
    return out
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ver"); ap.add_argument("seed", type=int); ap.add_argument("set")
    ap.add_argument("--device", default="0"); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    from ultralytics import YOLO
    m = YOLO(f"{H}/runs/{a.ver}_s{a.seed}/weights/best.pt")
    os.makedirs(f"{D}/cand", exist_ok=True); out = f"{D}/cand/{a.ver}_s{a.seed}_{a.set}.csv"; rows = []; allboxes = []
    scans = scans_for(a.set)[: a.limit or None]
    for si, (sid, f) in enumerate(scans):
        z = np.load(f); vol = z["vol"]; z0 = float(z["z0"]); sp = float(z["spacing"]); Z = vol.shape[2]; boxes = []
        for b0 in range(0, Z, 32):
            zz = list(range(b0, min(Z, b0 + 32)))
            ims = [np.stack([vol[:, :, int(np.clip(k + o, 0, Z - 1))] for o in (-2, 0, 2)], -1) for k in zz]
            res = m.predict(ims, imgsz=512, conf=0.01, iou=0.5, device=a.device, verbose=False)
            for k, r in zip(zz, res):
                if r.boxes is None or len(r.boxes) == 0: continue
                xy = r.boxes.xyxy.cpu().numpy(); c = r.boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), cf in zip(xy, c):
                    boxes.append([k, (y1 + y2) / 2, (x1 + x2) / 2, max(x2 - x1, y2 - y1) / 2, cf])
        allboxes.append(np.column_stack([np.full(len(boxes), si), np.array(boxes).reshape(-1, 5)]) if boxes else np.zeros((0, 6)))
        for c in link(np.array(boxes), sp):
            c.update(scan=sid, z_mm=z0 + c["zi"], spacing=sp); rows.append(c)
        if si % 20 == 0: print(si, "/", len(scans), flush=True)
    np.savez_compressed(out.replace(".csv", "_boxes.npz"), boxes=np.concatenate(allboxes), scans=np.array([s for s, _ in scans]))  # raw 2D boxes [scan_idx, z, row, col, r_px, conf]
    pd.DataFrame(rows).to_csv(out, index=False); print("wrote", out, len(rows), "candidates")
if __name__ == "__main__":
    main()
