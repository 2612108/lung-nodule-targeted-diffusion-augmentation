"""this study: YOLO dataset per arm = earlier benchmark LIDC train images + the arm's 1,000 inserted images (B, C, D); A = base only.
Symlinks in data/yolo_<arm>/{images,labels}/{train,val}; val is the unchanged LIDC val set."""
import os, sys, glob
D = "/data/paper17/data"; arm = sys.argv[1]; O = f"{D}/yolo_{arm}"
for kind in ("images", "labels"):
    for sp in ("train", "val"):
        os.makedirs(f"{O}/{kind}/{sp}", exist_ok=True)
        for f in glob.glob(f"{D}/yolo/{kind}/{sp}/*"):
            t = f"{O}/{kind}/{sp}/{os.path.basename(f)}"
            if not os.path.exists(t): os.symlink(f, t)
    if arm != "A":
        for f in glob.glob(f"{D}/arms/{arm}/{kind}/*"):
            t = f"{O}/{kind}/train/{os.path.basename(f)}"
            if not os.path.exists(t): os.symlink(f, t)
open(f"{O}/dataset.yaml", "w").write(f"path: {O}\ntrain: images/train\nval: images/val\nnames:\n  0: nodule\n")
print(arm, len(os.listdir(f"{O}/images/train")), "train images")
