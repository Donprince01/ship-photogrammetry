#!/bin/bash
# run31_chain.sh (2026-12-20): run31 = run30 + --cam-override work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json
# (the two aft-deck photos the BA solved as 75-80 mm telephoto from above the bridge, re-solved at 40/50 mm-eq standing
# on the deck behind the compass deck; as asked) + --gpu-frac 0.52 (Rhino holds 5.5 GB
# of the GPU; the tool's evaluation chunks went from 200k to 50k points, -1.5 GB peak, same results).
# Then: checks against run30 (after_run_gen.sh), CP/stern/deck probes, recess cut, oil-recovery arms + gangway
# (stowed_objects.py), photo texture, and Rhino on NEW HIDDEN layers (sections + the textured mesh). Never saves Rhino.
cd /c/Projects/Turva-Photogrammetry
R=run31; D=work-rs-data2/shipsdf; A=work-rs-data2/auto_points; BA=work-rs-data2/control-mesh-ba12; PY=.venv/Scripts/python.exe
SP=/c/Projects/Turva-Photogrammetry/scratch
export SHIPSDF_MESH_ARGS="--cp-clicks work-rs-data2/shipsdf/clicks_sight_20261219.csv"
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "$R training: $(grep -o -- '--cam-override [^ ]*\|--gpu-frac [^ ]*' $D/$R.cmd | tr '\n' ' ')"
PYTHONPATH=. $PY -u $(cat $D/$R.cmd) > $D/$R.out 2>&1
grep -q "^it  16000 " $D/$R.out || { log "$R training failed: $(grep -v Warning $D/$R.out | tail -n 2 | tr '\n' ' ')"; exit 1; }
log "$R training done"
bash $D/after_run_gen.sh $R $A/auto_all26_train_symfix.csv run30 $A/auto_all26_train_symfix.csv \
  $A/held_v12_symfix.csv $A/held_v11_symfix.csv $A/held_v10_symfix.csv $A/held_v9_symfix.csv > $D/after_$R.out 2>&1
log "$R checks done"
{ echo "control points, network vs mesh:"; PYTHONPATH=. $PY -u $SP/cp_net_vs_mesh.py $D/cp_overrides_20261219b.csv run26 run30 $R
  echo "field around the stern bumper points:"; PYTHONPATH=. $PY -u $SP/cp_probe.py $R 3,7
  echo "deck maps:"; PYTHONPATH=. $PY -u $SP/deck_maps.py $SP/deck_maps_run30_$R.jpg $D/run30 $D/$R; } > $D/stern_$R.out 2>&1
log "$R extra checks done"
bash $D/recess/recess_after.sh $R $D/recess/recess_$R.npz build --cp-clicks work-rs-data2/shipsdf/clicks_sight_20261219.csv \
  > $D/$R/recess.log 2>&1 || { log "$R recess failed: $(tail -n 2 $D/$R/recess.log | tr '\n' ' ')"; exit 1; }
PYTHONPATH=. $PY -u $D/recess/stowed_objects.py $R > $D/$R/stowed_objects.log 2>&1 \
  || { log "$R stowed objects failed: $(tail -n 2 $D/$R/stowed_objects.log | tr '\n' ' ')"; exit 1; }
log "$R recesses + arms + gangway done"
P=${R}_recobj_tex_$(date +%Y%m%d_%H%M)
PYTHONPATH=. $PY -u tools_shipsdf_texture.py $BA $D/$R --mesh sdf_recess_obj --page-h 9600 --trust $D/photo_trust_ba12_v4.txt \
  --prefix $P > $D/$R/texture_$P.log 2>&1 || { log "$R texture failed: $(tail -n 2 $D/$R/texture_$P.log | tr '\n' ' ')"; exit 1; }
log "$R texture done ($P)"
if PYTHONPATH=. $PY tools_rhino_send.py $D/$R/sections/rhino_put_sections.py > /dev/null; then
  sed "s/RUNNAME/$R/g" $SP/rhino_hide_tpl.py > $SP/rhino_hide_$R.py
  PYTHONPATH=. $PY tools_rhino_send.py $SP/rhino_hide_$R.py
  PYTHONPATH=. $PY tools_shipsdf_tex_rhino.py $D/$R $P --layer ShipSDF::${R}_recess_objects_photo_texture \
    --name "ShipSDF $R (on-deck cameras fixed) with recesses, oil-recovery arms and gangway, photo texture 1.5 cm ($P)" | tail -n 2
  log "$R in Rhino (hidden layers ShipSDF::${R}_sections, ShipSDF::${R}_recess_objects_photo_texture)"
else
  log "Rhino not reachable: $R not added"
fi
log "$R chain done"
