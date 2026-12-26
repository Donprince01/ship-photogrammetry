#!/bin/bash
# rhino_add_hidden.sh <run>: put <run>'s mesh and sections into the open Rhino document (listener on port 8765) on new,
# hidden layers ShipSDF::<run>_own_reconstruction / ShipSDF::<run>_sections; the visible model stays as it is. Never saves.
cd /c/Projects/Turva-Photogrammetry
R=$1; D=work-rs-data2/shipsdf; SP=/c/Projects/Turva-Photogrammetry/scratch
PY=.venv/Scripts/python.exe
PYTHONPATH=. $PY tools_rhino_send.py $D/$R/rhino/rhino_put_sdf_final_straight.py || { echo "Rhino not reachable, $R not added"; exit 0; }
PYTHONPATH=. $PY tools_rhino_send.py $D/$R/sections/rhino_put_sections.py
sed "s/RUNNAME/$R/g" $SP/rhino_hide_tpl.py > $SP/rhino_hide_$R.py
PYTHONPATH=. $PY tools_rhino_send.py $SP/rhino_hide_$R.py
