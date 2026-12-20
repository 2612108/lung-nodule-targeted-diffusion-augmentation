#!/bin/bash
# Amendment A4 queue: seeds 3 and 4, YOLO11n/26n, arms A-E (20 runs). One GPU job at a time, 8 CPU threads. Resumable.
cd /data/paper17
PY=python; PYY=python  # set to your environments (PyTorch/MONAI; Ultralytics)
export PYTHONPATH= OMP_NUM_THREADS=8
for s in 3 4; do for v in 11n 26n; do for a in A B C D E; do
  r=${a}_${v}; [ -f results/eval_${r}_s${s}.json ] && continue
  echo "$(date -u +%FT%TZ) start $r s$s"
  [ -f runs/${r}_s${s}/run_info.json ] || taskset -c 0-7 $PYY src/train_yolo.py $a $v $s >> logs/train_${r}_s${s}.log 2>&1 || { echo "train fail $r s$s"; continue; }
  for st in lidc_val lidc_test nlst501; do
    [ -f data/cand/${r}_s${s}_${st}.csv ] || taskset -c 0-7 $PYY src/detect.py $r $s $st >> logs/detect_${r}_s${s}.log 2>&1
  done
  $PY src/evaluate.py $r $s >> logs/eval_${r}_s${s}.log 2>&1 && echo "$(date -u +%FT%TZ) done $r s$s" || echo "eval fail $r s$s"
done; done; done
echo A4DONE
