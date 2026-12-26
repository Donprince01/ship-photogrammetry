#!/bin/bash
# night_29_30_post.sh <run>: everything after a run's training (2026-12-20): checks against run26 (the user's reference) and
# run28, the stern / control-point probes, Rhino (hidden layers), recesses cut, photo texture, Rhino (hidden layers).
cd /c/Projects/Turva-Photogrammetry
R=$1; D=work-rs-data2/shipsdf; A=work-rs-data2/auto_points; BA=work-rs-data2/control-mesh-ba12
SP=/c/Projects/Turva-Photogrammetry/scratch
PY=.venv/Scripts/python.exe
export SHIPSDF_MESH_ARGS="--cp-clicks work-rs-data2/shipsdf/clicks_sight_20261219.csv"
log() { echo "$(date '+%a %H:%M:%S') $*"; }
bash $D/after_run_gen.sh $R $A/auto_all26_train_symfix.csv run26 $A/auto_all26_train_symfix.csv \
  $A/held_v12_symfix.csv $A/held_v11_symfix.csv $A/held_v10_symfix.csv $A/held_v9_symfix.csv > $D/after_$R.out 2>&1
log "$R checks done"
{ echo "control points, network vs mesh:"; PYTHONPATH=. $PY -u $SP/cp_net_vs_mesh.py $D/cp_overrides_20261219b.csv run26 run28 $R
  echo "field around the stern bumper points:"; PYTHONPATH=. $PY -u $SP/cp_probe.py $R 3,7
  echo "control points by kind (field toward the cameras / away; scratchpad cp_kind_survey.py):"; PYTHONPATH=. $PY -u $SP/cp_kind_survey.py $R 6 2>&1 | grep -v "Warning\|warn(\|detach"
  echo "stern photos:"; PYTHONPATH=. $PY -u $SP/stern_masks.py $SP/stern_masks_$R.jpg $R 10 | tail -n 1
  echo "deck maps:"; PYTHONPATH=. $PY -u $SP/deck_maps.py $SP/deck_maps_run26_$R.jpg $D/run26 $D/$R; } > $D/stern_$R.out 2>&1
log "$R stern checks done"
bash $D/rhino_add_hidden.sh $R
log "$R in Rhino (hidden)"
bash $D/recess/recess_after.sh $R $D/recess/recess_$R.npz build --cp-clicks work-rs-data2/shipsdf/clicks_sight_20261219.csv \
  && bash $D/recess/recess_rhino.sh $R
P=${R}_recess_tex_$(date +%Y%m%d_%H%M)
PYTHONPATH=. $PY -u tools_shipsdf_texture.py $BA $D/$R --mesh sdf_recess --page-h 9600 --trust $D/photo_trust_ba12_v4.txt \
  --prefix $P > $D/$R/texture_$P.log 2>&1 \
  && PYTHONPATH=. $PY tools_shipsdf_tex_rhino.py $D/$R $P --layer ShipSDF::${R}_recesses_photo_texture \
       --name "ShipSDF $R with recesses, photo texture 1.5 cm ($P)"
log "$R recesses + photo texture done"
