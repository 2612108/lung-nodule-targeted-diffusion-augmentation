#!/bin/bash
# Run queue (Protocol_v1 + A1). One GPU job at a time, CPU limited to 8 threads. Resumable: finished steps are skipped.
cd /data/paper17
PY=python; PYY=python  # set to your environments (PyTorch/MONAI; Ultralytics)
export PYTHONPATH= OMP_NUM_THREADS=8
while pgrep -f src/train_diff.py >/dev/null; do sleep 120; done
grep -q DIFFDONE logs/diff_train.log || { echo "diffusion did not finish"; exit 1; }
for a in C D; do
  [ -f data/arms/${a}_conditions.csv ] || taskset -c 0-7 $PY src/insert.py $a >> logs/insert_$a.log 2>&1
  $PY src/make_arm_dataset.py $a
done
for s in 0 1 2; do for v in 11n 26n; do for a in A B C D; do
  r=${a}_${v}; [ -f results/eval_${r}_s${s}.json ] && continue
  echo "$(date -u +%FT%TZ) start $r s$s"
  taskset -c 0-7 $PYY src/train_yolo.py $a $v $s >> logs/train_${r}_s${s}.log 2>&1 || { echo "train fail $r s$s"; continue; }
  for st in lidc_val lidc_test nlst501; do
    [ -f data/cand/${r}_s${s}_${st}.csv ] || taskset -c 0-7 $PYY src/detect.py $r $s $st >> logs/detect_${r}_s${s}.log 2>&1
  done
  $PY src/evaluate.py $r $s >> logs/eval_${r}_s${s}.log 2>&1 && echo "$(date -u +%FT%TZ) done $r s$s"
done; done; done
echo ALLRUNSDONE
