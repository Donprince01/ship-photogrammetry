#!/bin/bash
# recess_after.sh <run> <carve-npz> build|nobuild [extra mesh args]: (re)build the recess volumes on <run>'s wall, then mesh
# <run> with the recesses cut (tools_shipsdf_carve.py, step 0.12 like finalize.sh) -> <run>/sdf_recess(_straight).obj.
# The run's own sdf_final mesh stays as it is. Rhino: recess_rhino.sh, after the mesh has been checked.
cd /c/Projects/Turva-Photogrammetry
R=$1; NPZ=$2; B=$3; shift 3
D=work-rs-data2/shipsdf; BA=work-rs-data2/control-mesh-ba12; PY=.venv/Scripts/python.exe
log() { echo "$(date '+%a %H:%M:%S') $*"; }
if [ "$B" = build ]; then
  PYTHONPATH=. $PY -u $D/recess/build_recess.py $R $NPZ || { log "$R recess build failed"; exit 1; }
fi
PYTHONPATH=. $PY -u tools_shipsdf_carve.py mesh $BA $D/$R --carve $NPZ --step 0.12 --name sdf_recess "$@" || { log "$R recess mesh failed"; exit 1; }
log "$R recess mesh done"
