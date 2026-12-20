"""this study copy of the earlier benchmark detector training (same recipe). Run name <arm>_<version>_s<seed>; data = data/yolo_<arm>.
Original: earlier benchmark detector training (protocol v1 section 3): one ultralytics YOLO version x seed, fixed recipe, no per-version tuning.
usage: venv/bin/python src/train_yolo.py <version> <seed>    (version in VERS); output runs/<version>_s<seed>/ (git-ignored)"""
import os, sys, json, time
from ultralytics import YOLO
H = "/data/paper17"
# COCO-pretrained weights where ultralytics provides them; YOLOv6n has only a config -> trained from scratch (stated in the paper)
VERS = {"v5n": "yolov5nu.pt", "v6n": "yolov6n.yaml", "v8n": "yolov8n.pt", "v9t": "yolov9t.pt", "v10n": "yolov10n.pt",
        "11n": "yolo11n.pt", "12n": "yolo12n.pt", "26n": "yolo26n.pt"}
def main(arm, ver, seed):
    os.makedirs(f"{H}/weights", exist_ok=True); os.chdir(f"{H}/weights")  # pretrained weights download here
    data = f"{H}/data/yolo_{arm}/dataset.yaml"; run = f"{arm}_{ver}_s{seed}"
    last = f"{H}/runs/{run}/weights/last.pt"; t0 = time.time()
    if os.path.exists(last):  # interrupted run (e.g. machine shutdown): resume the same run with its saved arguments
        YOLO(last).train(resume=True)
        json.dump(dict(version=ver, seed=seed, weights=VERS[ver], resumed=True, train_s_after_resume=round(time.time() - t0)),
                  open(f"{H}/runs/{run}/run_info.json", "w"), indent=1); return
    m = YOLO(VERS[ver])
    m.train(data=data, epochs=100, imgsz=512, batch=32, seed=seed, deterministic=True, patience=30, workers=4,
            project=f"{H}/runs", name=run, exist_ok=True, plots=False, verbose=False)
    json.dump(dict(version=ver, seed=seed, weights=VERS[ver], train_s=round(time.time() - t0)),
              open(f"{H}/runs/{run}/run_info.json", "w"), indent=1)
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
