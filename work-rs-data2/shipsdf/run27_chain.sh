#!/bin/bash
# run27_chain.sh (2026-12-19): run27 = run26 settings plus
#   * the user's deck remarks (points tool "Bow deck" / "Rear deck" / "Top deck"): --deck-photos deck_photos_20261219.tsv
#     (157 marked photos with a good BA12 camera, deck_photos_prep.py --max-err 8): 256 extra rays per step on their
#     decks; steep views of a marked deck count up to 4x, deck hits of photos not marked for that deck 0.3x (from step 2000)
#   * point 57 split into 57 and 87 (--cp-override cp_overrides_20261219.csv)
# checks against run26 on the same test points; Rhino (hidden layers).
cd /c/Projects/Turva-Photogrammetry
D=work-rs-data2/shipsdf; A=work-rs-data2/auto_points
PY=.venv/Scripts/python.exe
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "run27 training"
PYTHONPATH=. $PY -u $(cat $D/run27.cmd) > $D/run27.out 2>&1
grep -q "^it  16000 " $D/run27.out || { log "run27 failed"; tail -n 5 $D/run27.out; exit 1; }
bash $D/after_run_gen.sh run27 $A/auto_all26_train_symfix.csv run26 $A/auto_all26_train_symfix.csv \
  $A/held_v12_symfix.csv $A/held_v11_symfix.csv $A/held_v10_symfix.csv $A/held_v9_symfix.csv > $D/after_run27.out 2>&1
log "run27 checks done"
bash $D/rhino_add_hidden.sh run27
log "run27 in Rhino (hidden)"
log "run27 chain done"
