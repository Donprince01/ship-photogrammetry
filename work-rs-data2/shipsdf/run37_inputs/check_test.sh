#!/bin/bash
# check_test.sh <label>=<run folder or folder:model> ...   the checks for run 37's short tests, side by side on the processor (about a minute)
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=. CUDA_VISIBLE_DEVICES=-1; PY=.venv/Scripts/python.exe; T=$(mktemp -d)
nice -n 5 $PY analysis/ship_roughness.py "$@" --threads 3 > $T/a 2>&1 &
nice -n 5 $PY analysis/ship_dense_check.py "$@" --points work-rs-data2/ship-points/${DENSE:-dense2} > $T/b 2>&1 &
nice -n 5 $PY analysis/ship_sight_check.py "$@" > $T/c 2>&1 &
wait; tail -n 8 $T/a; echo; tail -n ${LINES_B:-6} $T/b; echo; tail -n 6 $T/c; rm -r $T
