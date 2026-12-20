"""this study figures (B/W-readable: grey levels + hatching + markers, text >= 8 pt at 17.5 cm width). Reads results/analysis.json,
results/eval_*.json and data images. usage: figures.py [H]  -> manuscript/figs/Figure_{2,3,4}.pdf/.png
Fig 2: example nodules (rows: real <6 mm, B, C, D) at the same sites. Fig 3: NLST-501 <6 mm sensitivity per arm and detector with 95% CI
of the difference to A shown as text. Fig 4: FROC (NLST-501) per arm, seed mean, YOLO11n and YOLO26n panels."""
import sys, os, glob, json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
H = sys.argv[1] if len(sys.argv) > 1 else "/data/paper17"; O = f"{H}/manuscript/figs"; os.makedirs(O, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.linewidth": 0.8})
ARMS = ["A", "B", "C", "D", "E"]; NAMES = dict(A="A none", B="B copy-paste", C="C diffusion (all)", D="D diffusion (<6 mm)", E="E oversampling")
GREY = dict(A="#257de0", B="#f47230", C="#00b894", D="#f2a600", E="#ee7fac"); HATCH = dict(A="", B="//", C="..", D="\\\\", E="xx")
MARK = dict(A="o", B="s", C="^", D="D", E="v"); LS = dict(A="-", B="--", C=":", D="-", E="-.")
def fig3():
    Z = json.load(open(f"{H}/results/analysis.json")); dets = [d for d in ("11n", "26n", "r3d") if "sens_lt6" in Z["detectors"].get(d, {})]
    fig, ax = plt.subplots(figsize=(6.9, 3.0)); w = 0.15; lab = dict(**{"11n": "YOLO11n", "26n": "YOLO26n", "r3d": "3D RetinaNet"})
    for j, det in enumerate(dets):
        s = Z["detectors"][det]["sens_lt6"]["nlst501"]; mx = [max(s.values())]
        for i, a in enumerate(ARMS):
            if a not in s: continue
            x = j + (i - 2) * w; ax.bar(x, s[a], w, color=GREY[a], hatch=HATCH[a], edgecolor="black", linewidth=0.7, label=NAMES[a] if j == 0 else None)
            fs = sorted(glob.glob(f"{H}/data/eval/{a}_{det}_s[0-9].csv")); pts = []
            for q in fs:
                e = pd.read_csv(q); e = e[(e.set == "nlst501") & (e.diameter >= 3) & (e.diameter < 6)]; pts.append(e.detected.mean())
            mx.append(max(pts)); ax.plot([x] * len(pts), pts, "o", ms=3, mfc="white", mec="black", mew=0.7, zorder=5)
        p = Z["detectors"][det]["primary"].get("D-A")
        if p: ax.text(j, max(mx) + 0.03, (f"D−A {100*p['diff']:+.1f} pp\n({100*p['ci'][0]:+.1f} to {100*p['ci'][1]:+.1f})").replace("-", "−"), ha="center", fontsize=8)
    ax.set_xticks(range(len(dets))); ax.set_xticklabels([lab[d] for d in dets]); ax.set_ylabel("Sensitivity (%), nodules <6 mm\n(NLST-501)")
    ax.set_ylim(0, 0.5); ax.set_yticks([0, .1, .2, .3, .4, .5]); ax.set_yticklabels(["0", "10", "20", "30", "40", "50"]); ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12)); fig.tight_layout()
    for e in ("pdf", "png"): fig.savefig(f"{O}/Figure_3.{e}", dpi=600 if e == "png" else None)
def fig4():
    fps = ["0.125", "0.25", "0.5", "1", "2", "4", "8"]; fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.8), sharey=True)
    for ax, det, t in zip(axs, ("11n", "26n"), ("YOLO11n", "YOLO26n")):
        for a in ARMS:
            js = [json.load(open(f)) for f in sorted(glob.glob(f"{H}/results/eval_{a}_{det}_s[0-9].json"))]
            js = [j for j in js if "froc" in j.get("nlst501", {})]
            if not js: continue
            y = np.mean([[j["nlst501"]["froc"][f] for f in fps] for j in js], 0)
            ax.plot([float(f) for f in fps], y, LS[a], marker=MARK[a], color=GREY[a], mec="black", mew=0.5, mfc=GREY[a], ms=4.5, lw=1.4, label=NAMES[a])
        ax.set_xscale("log", base=2); ax.set_xticks([0.125, 0.25, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(["1/8", "1/4", "1/2", "1", "2", "4", "8"])
        ax.set_xlabel("False positives per scan"); ax.set_title(t, fontsize=9); ax.grid(alpha=0.3, lw=0.5)
    axs[0].set_ylabel("Sensitivity (NLST-501, all)"); axs[1].legend(fontsize=8, frameon=False, loc="lower right"); fig.tight_layout()
    for e in ("pdf", "png"): fig.savefig(f"{O}/Figure_4.{e}", dpi=600 if e == "png" else None)
def fig2(n=6):
    D = f"{H}/data"; St = pd.read_csv(f"{D}/arms/sites.csv").head(n); N = pd.read_csv(f"{D}/meta/nodules.csv")
    R = N[(N.split == "train") & (N.ref == True) & (N.diameter >= 3) & (N.diameter < 6)].head(n)
    fig, axs = plt.subplots(4, n, figsize=(4.55, 3.3))
    for i, (_, r) in enumerate(R.iterrows()):
        z = np.load(f"{D}/vol/{r.scan}.npz"); v = z["vol"]; k = int(round(r.z_mm - float(z["z0"]))); rr, cc = int(r.row), int(r.col)
        axs[0, i].imshow(v[max(0, rr - 24):rr + 24, max(0, cc - 24):cc + 24, k], cmap="gray", vmin=0, vmax=255)
    for row, arm in enumerate("BCD", start=1):
        for i, s in St.iterrows():
            im = np.asarray(Image.open(f"{D}/arms/{arm}/images/syn{arm}_{s.site:04d}.png"))[:, :, 1]
            axs[row, i].imshow(im[s.row - 24:s.row + 24, s.col - 24:s.col + 24], cmap="gray", vmin=0, vmax=255)
    for a in axs.ravel(): a.set_xticks([]); a.set_yticks([])
    for row, t in enumerate(["Real <6 mm", "B copy-paste", "C diffusion\n(all sizes)", "D diffusion\n(<6 mm)"]): axs[row, 0].set_ylabel(t, fontsize=8)
    fig.tight_layout(h_pad=0.2, w_pad=0.2)
    for e in ("pdf", "png"): fig.savefig(f"{O}/Figure_2.{e}", dpi=600 if e == "png" else None)
if __name__ == "__main__":
    fig2()
    if os.path.exists(f"{H}/results/analysis.json"): fig3()
    fig4()
    print("FIGSDONE", sorted(os.listdir(O)))
