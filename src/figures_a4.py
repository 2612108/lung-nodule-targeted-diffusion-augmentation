"""Draft 4 figures 3 and 4 and exploratory small-nodule FROC (five seeds). Post hoc and descriptive: sens of nodules 3-<6 mm at matched FP/scan on NLST-501.
Reads results/analysis_36runs_3seeds.json, results/analysis_a4.json, data/cand, data/eval. Writes results/explore_a4.json, manuscript/figs/Figure_{3,4}."""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/data/paper17/src")
from evaluate import match, FPS
from figures import ARMS, NAMES, GREY, HATCH, MARK, LS
H = "/data/paper17"; O = f"{H}/manuscript/figs"; DET = [("11n", "YOLO11n"), ("26n", "YOLO26n")]; SEEDS = range(5)
def compute():
    out = {}
    for d, _ in DET:
        for a in ARMS:
            small, allr, bins = [], [], {"3-4.5": [], "4.5-6": []}
            for s in SEEDS:
                C, R, n = match("nlst501", f"{a}_{d}", s); fp = np.sort(C[C.hit < 0].score.values)[::-1]
                best = C[C.hit >= 0].groupby("hit").score.max().reindex(R.index).fillna(-1); lt = (R.diameter >= 3) & (R.diameter < 6)
                thr = [fp[int(f * n)] if int(f * n) < len(fp) else 0.0 for f in FPS]
                small.append([float((best[lt] > t).mean()) for t in thr]); allr.append([float((best > t).mean()) for t in thr])
                e = pd.read_csv(f"{H}/data/eval/{a}_{d}_s{s}.csv"); e = e[e.set == "nlst501"]
                for k, lo, hi in (("3-4.5", 3, 4.5), ("4.5-6", 4.5, 6)): q = e[(e.diameter >= lo) & (e.diameter < hi)]; bins[k].append(float(q.detected.mean()))
                ref = json.load(open(f"{H}/results/eval_{a}_{d}_s{s}.json"))["nlst501"]["froc"]; assert np.allclose(allr[-1], list(ref.values())), (a, d, s)
            out[f"{a}_{d}"] = dict(small=small, all=allr, bins=bins)
    json.dump(dict(fps=FPS, runs=out), open(f"{H}/results/explore_a4.json", "w"), indent=1); return out
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.linewidth": 0.8})
f1 = lambda c: f"{100*c['diff']:+.1f} ({100*c['ci'][0]:+.1f} to {100*c['ci'][1]:+.1f})".replace("-", "−")
def fig3():
    Z3 = json.load(open(f"{H}/results/analysis_36runs_3seeds.json"))["detectors"]; Z5 = json.load(open(f"{H}/results/analysis_a4.json"))["lt6"]
    fig, ax = plt.subplots(figsize=(5.9, 3.4)); w = 0.16
    for j, (d, t) in enumerate(DET):
        for i, a in enumerate(ARMS):
            c = Z5[d]["D-A" if a == "D" else f"D-{a}"]; v = np.array(c["sens_x"] if a == "D" else c["sens_y"]) * 100; x = j + (i - 2) * w
            ax.bar(x, v.mean(), w, color=GREY[a], hatch=HATCH[a], edgecolor="black", lw=0.7, label=NAMES[a] if j == 0 else None)
            ax.plot(x + np.array([-.04, 0, .04]), v[:3], "o", ms=3.5, mfc="white", mec="black", mew=0.7, zorder=5, label="Seeds 0–2" if i + j == 0 else None)
            ax.plot(x + np.array([-.02, .02]), v[3:], "^", ms=4, mfc="black", mec="black", mew=0.5, zorder=5, label="Seeds 3–4" if i + j == 0 else None)
        ax.text(j, 35.5, f"D−A, pp (95% CI)\n3 seeds: {f1(Z3[d]['primary']['D-A'])}\n5 seeds: {f1(Z5[d]['D-A'])}", ha="center", fontsize=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels([t for _, t in DET]); ax.set_ylabel("Sensitivity (%), nodules of\n3 to <6 mm (NLST-501)"); ax.set_ylim(0, 45); ax.set_xlim(-.55, 1.55)
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.46, -0.1), columnspacing=1.2); fig.tight_layout()
    for e in ("pdf", "png"): fig.savefig(f"{O}/Figure_3.{e}", dpi=600)
def fig4(R):
    fig, axs = plt.subplots(2, 2, figsize=(5.9, 5.2), sharex=True, sharey="row")
    for r, (k, yl) in enumerate((("small", "Sensitivity (%),\nnodules of 3 to <6 mm"), ("all", "Sensitivity (%),\nall nodules"))):
        for c, (d, t) in enumerate(DET):
            ax = axs[r, c]
            for a in ARMS: ax.plot(FPS, 100 * np.mean(R[f"{a}_{d}"][k], 0), LS[a], marker=MARK[a], color=GREY[a], mec="black", mew=0.5, ms=4.5, lw=1.4, label=NAMES[a])
            ax.set_xscale("log", base=2); ax.set_xticks(FPS); ax.set_xticklabels(["1/8", "1/4", "1/2", "1", "2", "4", "8"]); ax.grid(alpha=.3, lw=.5); ax.set_ylim(0, 75 if r == 0 else 85)
            ax.text(.03, .95, f"({'abcd'[2*r+c]}) {t}", transform=ax.transAxes, va="top", fontsize=9, fontweight="bold")
            if r: ax.set_xlabel("False positives per scan")
        axs[r, 0].set_ylabel(yl)
    fig.legend(*axs[0, 0].get_legend_handles_labels(), ncol=5, fontsize=8, frameon=False, loc="lower center", columnspacing=0.8, handlelength=1.8, handletextpad=0.4); fig.tight_layout(rect=(0, .045, 1, 1))
    for e in ("pdf", "png"): fig.savefig(f"{O}/Figure_4.{e}", dpi=600)
if __name__ == "__main__":
    R = compute(); fig3(); fig4(R)
    for k, v in R.items(): print(k, "small@FPS", np.round(100 * np.mean(v["small"], 0), 1), "bins", {b: round(100 * np.mean(q), 1) for b, q in v["bins"].items()})
