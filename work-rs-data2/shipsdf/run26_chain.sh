#!/bin/bash
# run26_chain.sh (2026-12-19): run26 = run25 settings with the midship symmetry fix (--sym-fix points/ties moved to the mean
# half-breadth, --sym-zone no asymmetric correction on the outer midship hull); checks against run25 on the fixed test points;
# Rhino (hidden).
cd /c/Projects/Turva-Photogrammetry
D=work-rs-data2/shipsdf; A=work-rs-data2/auto_points
PY=.venv/Scripts/python.exe
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "run26 training"
PYTHONPATH=. $PY -u $(cat $D/run26.cmd) > $D/run26.out 2>&1
grep -q "^it  16000 " $D/run26.out || { log "run26 failed"; tail -n 5 $D/run26.out; exit 1; }
bash $D/after_run_gen.sh run26 $A/auto_all26_train_symfix.csv run25 $A/auto_all26_train.csv \
  $A/held_v12_symfix.csv $A/held_v11_symfix.csv $A/held_v10_symfix.csv $A/held_v9_symfix.csv > $D/after_run26.out 2>&1
log "run26 checks done"
bash $D/rhino_add_hidden.sh run26
log "run26 in Rhino (hidden)"
log "run26 chain done"
