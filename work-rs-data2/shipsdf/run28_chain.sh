#!/bin/bash
# run28_chain.sh (2026-12-19 23:2x): run28 = run26 settings (no deck weighting; it made no difference in run27) plus
#   * trust v5 (photo_trust_ba12_v5.txt): 29 photos whose BA12 cameras miss the user's stern clicks by 25-140 px dropped,
#     27 more without mask loss (crane / quay in front of the stern, or ~20 px off there). Their masks pushed the stern in:
#     the stern bumper (CPs 3/7) was ~30 cm too narrow in every run.
#   * points 57/87/88/89 re-solved from all user clicks (--cp-override cp_overrides_20261219b.csv; 88/89 = stairs, new)
#   * sight lines only from clicks within 20 px of their point (--cp-clicks clicks_sight_20261219.csv), also for the mesh
# checks against run27; stern / CP checks; Rhino (hidden layers).
cd /c/Projects/Turva-Photogrammetry
D=work-rs-data2/shipsdf; A=work-rs-data2/auto_points
SP=/c/Projects/Turva-Photogrammetry/scratch
PY=.venv/Scripts/python.exe
export SHIPSDF_MESH_ARGS="--cp-clicks work-rs-data2/shipsdf/clicks_sight_20261219.csv"
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "run28 training"
PYTHONPATH=. $PY -u $(cat $D/run28.cmd) > $D/run28.out 2>&1
grep -q "^it  16000 " $D/run28.out || { log "run28 failed"; tail -n 5 $D/run28.out; exit 1; }
bash $D/after_run_gen.sh run28 $A/auto_all26_train_symfix.csv run27 $A/auto_all26_train_symfix.csv \
  $A/held_v12_symfix.csv $A/held_v11_symfix.csv $A/held_v10_symfix.csv $A/held_v9_symfix.csv > $D/after_run28.out 2>&1
log "run28 checks done"
{ echo "control points, network vs mesh:"; PYTHONPATH=. $PY -u $SP/cp_net_vs_mesh.py $D/cp_overrides_20261219b.csv run27 run28
  echo "field around the stern bumper points:"; PYTHONPATH=. $PY -u $SP/cp_probe.py run28 3,7
  echo "stern photos:"; PYTHONPATH=. $PY -u $SP/stern_masks.py $SP/stern_masks_run28.jpg run28 10 | tail -n 1
  echo "deck maps:"; PYTHONPATH=. $PY -u $SP/deck_maps.py $SP/deck_maps_run27_run28.jpg $D/run27 $D/run28; } > $D/stern_run28.out 2>&1
log "run28 stern checks done"
bash $D/rhino_add_hidden.sh run28
log "run28 in Rhino (hidden)"
log "run28 chain done"
