#!/bin/bash
# watch_run.sh <run> <iters...>: evaluate each checkpoint as soon as training logs it
cd /c/Projects/Turva-Photogrammetry
run=$1; shift
for it in "$@"; do
  pat=$(printf "^it %6d " $it)
  until grep -q "$pat" work-rs-data2/shipsdf/$run/train.log 2>/dev/null; do sleep 20; done
  sleep 25
  echo "=== $run it$it ==="
  work-rs-data2/shipsdf/eval_ckpt.sh $run it$it
done
