#!/bin/bash
# Amendment A2 queue: waits for run_all.sh (24 YOLO runs), then arm E (6 YOLO runs), then 3D RetinaNet A/D x 3 seeds.
cd /data/paper17
PY=python; PYY=python  # set to your environments (PyTorch/MONAI; Ultralytics)
export PYTHONPATH= OMP_NUM_THREADS=8
for s in 0 1 2; do for v in 11n 26n; do
  r=E_${v}; [ -f results/eval_${r}_s${s}.json ] && continue
  echo "$(date -u +%FT%TZ) start $r s$s"
  [ -f runs/${r}_s${s}/run_info.json ] || taskset -c 0-7 $PYY src/train_yolo.py E $v $s >> logs/train_${r}_s${s}.log 2>&1 || { echo "train fail $r s$s"; continue; }
  for st in lidc_val lidc_test nlst501; do
    [ -f data/cand/${r}_s${s}_${st}.csv ] || taskset -c 0-7 $PYY src/detect.py $r $s $st >> logs/detect_${r}_s${s}.log 2>&1
  done
  $PY src/evaluate.py $r $s >> logs/eval_${r}_s${s}.log 2>&1 && echo "$(date -u +%FT%TZ) done $r s$s"
done; done
grep -q MAKEDDONE logs/makeD.log || { echo "arm D 3D volumes missing"; exit 1; }
[ -f results/r3d_speed.json ] || taskset -c 0-7 $PY src/det3d.py train A 0 --iters 100000 --speedtest >> logs/r3d_speed.log 2>&1
[ -f results/r3d_speed.json ] || { echo "r3d speed test fail"; exit 1; }
echo "$(date -u +%FT%TZ) r3d iters $(cat results/r3d_speed.json)"
for s in 0 1 2; do for a in A D; do
  r=${a}_r3d; [ -f results/eval_${r}_s${s}.json ] && continue
  echo "$(date -u +%FT%TZ) start $r s$s"
  [ -f runs3d/${r}_s${s}/model.pt ] || taskset -c 0-7 $PY src/det3d.py train $a $s >> logs/train_${r}_s${s}.log 2>&1
  [ -f runs3d/${r}_s${s}/model.pt ] || { echo "train fail $r s$s"; continue; }
  for st in lidc_val lidc_test nlst501; do
    [ -f data/cand/${r}_s${s}_${st}.csv ] || taskset -c 0-7 $PY src/det3d.py infer $a $s $st >> logs/infer_${r}_s${s}.log 2>&1
  done
  $PY src/evaluate.py $r $s >> logs/eval_${r}_s${s}.log 2>&1 && echo "$(date -u +%FT%TZ) done $r s$s"
done; done
echo EXTRADONE
