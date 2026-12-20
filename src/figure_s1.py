"""this study Fig S1: training loss of the six 3D RetinaNet runs (mean of 15 logged values), Amendment A3.3."""
import re, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = "/data/paper17"; plt.rcParams.update({"font.size": 9})
fig, axs = plt.subplots(1, 2, figsize=(5.9, 2.7), sharey=True)
for ax, a, t in zip(axs, "AD", ("Arm A (no addition)", "Arm D (targeted diffusion)")):
    for s, ls, cl in zip((0, 1, 2), ("-", "--", ":"), ("#257de0", "#f47230", "#00b894")):
        v = np.array([[float(x) for x in re.match(r"it (\d+) loss ([\d.]+)", l).groups()] for l in open(f"{H}/runs3d/{a}_r3d_s{s}/train.log") if l.startswith("it ")])
        n = len(v) // 15 * 15; m = v[:n].reshape(-1, 15, 2).mean(1)
        ax.plot(m[:, 0] / 1000, m[:, 1], ls, color=cl, lw=1.6, label=f"seed {s}")
        k = v[:, 0] > 0.8 * v[-1, 0]; print(a, s, round(v[k, 1].mean(), 3))
    ax.set_title(t, fontsize=9); ax.set_xlabel("Iteration (thousands)"); ax.set_ylim(0, 0.8); ax.grid(alpha=.3, lw=.5); ax.legend(fontsize=8, frameon=False, loc="lower left")
axs[0].set_ylabel("Training loss"); fig.tight_layout()
for e in ("pdf", "png"): fig.savefig(f"{H}/manuscript/figs/Figure_S1.{e}", dpi=600 if e == "png" else None)
