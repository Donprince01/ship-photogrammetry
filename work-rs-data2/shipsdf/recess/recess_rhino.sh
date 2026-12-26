#!/bin/bash
# recess_rhino.sh <run>: put <run>/sdf_recess_straight into the open Rhino document (listener on port 8765) on a new hidden
# layer ShipSDF::<run>_recesses. Nothing else in the document changes. Never saves.
cd /c/Projects/Turva-Photogrammetry
R=$1; D=work-rs-data2/shipsdf; BA=work-rs-data2/control-mesh-ba12; PY=.venv/Scripts/python.exe
SP=/c/Projects/Turva-Photogrammetry/scratch
PYTHONPATH=. $PY tools_shipsdf_rhino.py $D/$R $BA/rhino/ba12_to_rhino.json --mesh sdf_recess_straight --layer ShipSDF::${R}_recesses \
  --name "ShipSDF ${R} with recesses cut (lifeboat bay, gangway notch, paravane openings, fwd walkway cutaways, anchor pockets)" --no-send
PYTHONPATH=. $PY tools_rhino_send.py $D/$R/rhino/rhino_put_sdf_recess_straight.py || { echo "Rhino not reachable, $R recesses not added"; exit 0; }
sed "s/RUNNAME/$R/g" $SP/rhino_hide_recess_tpl.py > $SP/rhino_hide_recess_$R.py
PYTHONPATH=. $PY tools_rhino_send.py $SP/rhino_hide_recess_$R.py
