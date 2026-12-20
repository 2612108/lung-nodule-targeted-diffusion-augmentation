"""this study Fig 1 schematic: pure black/white, square thick boxes, text >= 8 pt at 17.5 cm width."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(6.9, 4.0)); ax.set_xlim(-0.5, 100.5); ax.set_ylim(-1.5, 60); ax.axis("off")
def box(x, y, w, h, t, bold=False):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, lw=1.8, ec="black")); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontweight="bold" if bold else None, linespacing=1.25)
def arr(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, lw=1.4, color="black", shrinkA=0, shrinkB=0))
box(0, 49, 75, 10, "LIDC-IDRI training set: 629 scans, 834 nodules\n15,888 images, the same in all arms")
arms = ["A\nno addition", "B\ncopy-paste\nreal <6 mm", "C\ndiffusion\nall sizes", "D\ndiffusion\n<6 mm", "E\noversample\nreal <6 mm"]
for i, t in enumerate(arms): box(i * 15.25, 31, 14, 13, t, bold=(i == 3)); arr(7 + i * 15.25, 49, 7 + i * 15.25, 44)
box(0, 18, 14, 9, "0 images\nadded"); box(15.25, 18, 44.5, 9, "1,000 nodules inserted at\nthe same 1,000 sites"); box(61, 18, 14, 9, "1,000\ncopies")
for i in range(5): arr(7 + i * 15.25, 31, 7 + i * 15.25, 27)
box(81, 18, 19, 41, "Detectors\n\nYOLO11n\nYOLO26n\narms A to E\n3 + 2 seeds\n\n3D RetinaNet\narms A and D\n3 seeds")
ax.plot([7, 78, 78], [15.5, 15.5, 22.5], color="black", lw=1.4); arr(78, 22.5, 81, 22.5)
for x in (7, 37.5, 68): ax.plot([x, x], [18, 15.5], color="black", lw=1.4)
box(0, 0, 100, 13, "Threshold: 1 false positive per scan on LIDC validation\nTests: LIDC test (179 scans) and external NLST-501 (492 screening scans)\nPrimary end point: sensitivity for nodules of 3 to <6 mm on NLST-501, D − A"); arr(90.5, 18, 90.5, 13)
for e in ("pdf", "png"): fig.savefig(f"/data/paper17/manuscript/figs/Figure_1.{e}", dpi=600 if e == "png" else None, bbox_inches="tight")
