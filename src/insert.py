"""this study arms B/C/D (Protocol_v1 + A1): N=1000 insertion sites shared by all arms (seed 1700).
Site: random LIDC TRAIN scan and 1-mm slice z with no reference/irrelevant annotation within 10 mm (3D), 2 <= z < Z-2, centre pixel in
lung parenchyma (uint8 < 109 i.e. HU < -400, inside the body: lung components not touching the image border) and >= 90% of the insertion disk in lung.
B: copy-paste of a real LIDC TRAIN nodule of 3 to <6 mm (random flip/rot90), disk region pasted.
B uses a tight disk (0.5*diameter/spacing + 1 px). Lung mask keeps air components of >= 3000 px only.
C: diffusion, type and diameter drawn from the overall LIDC TRAIN reference nodules.  D: diffusion, drawn from LIDC TRAIN nodules of 3 to <6 mm.
Composite = context outside the disk, generated/pasted inside (feathered 2-px edge). One 2.5D YOLO image (z-2, z, z+2) per site;
label = square box of side diameter/spacing (+2 px) at the site. Writes data/arms/<arm>/images|labels and data/arms/sites.csv."""
import os, sys, numpy as np, pandas as pd, torch
from scipy import ndimage
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
H = "/data/paper17"; D = f"{H}/data"; N_SITES = int(os.environ.get("NSITES", 1000)); rng = np.random.RandomState(1700)
N = pd.read_csv(f"{D}/meta/nodules.csv"); S = pd.read_csv(f"{D}/meta/scans.csv")
TR = N[(N.split == "train") & (N.ref == True)].reset_index(drop=True); TY = {"solid": 0, "partsolid": 1, "nonsolid": 2}
yy, xx = np.mgrid[0:64, 0:64]; RR = np.sqrt((yy - 31.5) ** 2 + (xx - 31.5) ** 2)
def disk(diam, sp): return 0.75 * diam / sp + 3
def lung_mask(sl):
    air = sl < 109; lab, n = ndimage.label(air); border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    sizes = ndimage.sum(air, lab, range(1, n + 1))  # keep large components only (lungs), drop trachea/bowel gas
    return np.isin(lab, [k for k in range(1, n + 1) if k not in border and sizes[k - 1] >= 3000])
def sites():
    out = []; scans = S[S.split == "train"].scan.values
    while len(out) < N_SITES:
        sc = scans[rng.randint(len(scans))]; v = np.load(f"{D}/vol/{sc}.npz"); vol, z0, sp = v["vol"], float(v["z0"]), float(v["spacing"])
        ann = N[N.scan == sc]; z = rng.randint(2, vol.shape[2] - 2)
        lm = lung_mask(vol[:, :, z]); cand = np.argwhere(lm[40:-40, 40:-40]) + 40
        if len(cand) == 0: continue
        r, c = cand[rng.randint(len(cand))]
        if len(ann):
            d = np.sqrt(((ann.row - r) * sp) ** 2 + ((ann.col - c) * sp) ** 2 + (ann.z_mm - (z0 + z)) ** 2)
            if (d < 10 + ann.diameter / 2).any(): continue
        rad = disk(6, sp)  # check room for the largest targeted size
        if lm[r - 32:r + 32, c - 32:c + 32][RR <= rad].mean() < 0.9: continue
        out.append(dict(site=len(out), scan=sc, z=z, row=int(r), col=int(c), spacing=sp))
    return pd.DataFrame(out)
def draw(pool):
    k = rng.randint(len(pool)); return TY[pool.type.iloc[k]], float(pool.diameter.iloc[k]), k
def save(arm, s, patch3, diam):
    v = np.load(f"{D}/vol/{s.scan}.npz")["vol"]; r, c, z = s.row, s.col, s.z
    ch = [v[:, :, z + o].copy() for o in (-2, 0, 2)]
    for j in range(3): ch[j][r - 32:r + 32, c - 32:c + 32] = patch3[j]
    name = f"syn{arm}_{s.site:04d}"; os.makedirs(f"{D}/arms/{arm}/images", exist_ok=True); os.makedirs(f"{D}/arms/{arm}/labels", exist_ok=True)
    Image.fromarray(np.stack(ch, -1)).save(f"{D}/arms/{arm}/images/{name}.png")
    Hh, Ww = v.shape[:2]; side = diam / s.spacing + 2
    open(f"{D}/arms/{arm}/labels/{name}.txt", "w").write(f"0 {c / Ww:.6f} {r / Hh:.6f} {side / Ww:.6f} {side / Hh:.6f}\n")
def blend(ctx, gen, rad):
    w = np.clip((rad + 1 - RR) / 2, 0, 1)[None]; return (ctx * (1 - w) + gen * w).round().clip(0, 255).astype(np.uint8)
if __name__ == "__main__":
    arm = sys.argv[1]
    if not os.path.exists(f"{D}/arms/sites.csv"): os.makedirs(f"{D}/arms", exist_ok=True); sites().to_csv(f"{D}/arms/sites.csv", index=False)
    St = pd.read_csv(f"{D}/arms/sites.csv"); rng = np.random.RandomState({"B": 1, "C": 2, "D": 3}[arm])
    small = TR[(TR.diameter >= 3) & (TR.diameter < 6)].reset_index(drop=True)
    ctxs = []
    for _, s in St.iterrows():
        v = np.load(f"{D}/vol/{s.scan}.npz")["vol"]; ctxs.append(np.stack([v[s.row - 32:s.row + 32, s.col - 32:s.col + 32, s.z + o] for o in (-2, 0, 2)]))
    ctxs = np.array(ctxs, np.float32)
    if arm == "B":
        P = np.load(f"{D}/diff/patches_train.npz"); ids = list(P["ids"]); key = [f"{r.scan}|{r.cluster}" for _, r in small.iterrows()]
        idx = [ids.index(k) for k in key if k in ids]
        for i, s in St.iterrows():
            j = idx[rng.randint(len(idx))]; p = P["x"][j].astype(np.float32); p = np.rot90(p, rng.randint(4), (1, 2))
            if rng.rand() < 0.5: p = p[:, :, ::-1]
            rad = 0.5 * float(P["diam"][j]) / float(P["spacing"][j]) + 1  # copy-paste: tight disk around the real nodule
            save(arm, s, blend(ctxs[i], p, rad), float(P["diam"][j]))
    else:
        import train_diff as TD
        from monai.networks.schedulers import DDIMScheduler
        pool = TR if arm == "C" else small
        conds = [draw(pool)[:2] for _ in range(len(St))]
        net = TD.make_model().cuda().eval(); net.load_state_dict(torch.load(f"{D}/diff/unet.pt", map_location="cuda"))
        sch = DDIMScheduler(num_train_timesteps=1000, schedule="scaled_linear_beta", beta_start=0.0005, beta_end=0.0195); sch.set_timesteps(100)
        g = torch.Generator(device="cuda").manual_seed({"C": 2, "D": 3}[arm]); B_ = 100
        for b0 in range(0, len(St), B_):
            sl = slice(b0, min(b0 + B_, len(St))); n = sl.stop - sl.start
            ty = torch.tensor([conds[i][0] for i in range(sl.start, sl.stop)]); dm = torch.tensor([conds[i][1] for i in range(sl.start, sl.stop)], dtype=torch.float32)
            sp = torch.tensor(St.spacing.values[sl], dtype=torch.float32); m, c = TD.cond(ty, dm, sp)
            ctx = torch.tensor(ctxs[sl]).cuda() / 127.5 - 1; m, c = m.cuda(), c.cuda(); x = torch.randn(n, 3, 64, 64, device="cuda", generator=g)
            with torch.no_grad():
                for t in sch.timesteps:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        eps = net(torch.cat([x, ctx * (1 - m), m, c], 1), timesteps=torch.full((n,), int(t), device="cuda"))
                    x, _ = sch.step(eps.float(), t, x)
            gen = ((x.clamp(-1, 1) + 1) * 127.5).cpu().numpy()
            for k, i in enumerate(range(sl.start, sl.stop)):
                rad = disk(conds[i][1], float(St.spacing.iloc[i])); save(arm, St.iloc[i], blend(ctxs[i], gen[k], rad), conds[i][1])
            print(arm, sl.stop, flush=True)
        pd.DataFrame(dict(site=St.site, type=[c[0] for c in conds], diameter=[c[1] for c in conds])).to_csv(f"{D}/arms/{arm}_conditions.csv", index=False)
    print("INSERTDONE", arm)
