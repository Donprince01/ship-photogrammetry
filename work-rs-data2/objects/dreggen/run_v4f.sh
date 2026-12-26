#!/bin/bash
# the finished DREGGEN: v4's trained field with the measured plates and bars of object.json ("finish"), then paste, texture, Rhino files
set -e
cd /c/Projects/Turva-Photogrammetry
export PYTHONPATH=.
PY=.venv/Scripts/python.exe
echo "$(date +%T) mesh"
$PY tools_shipsdf_object.py mesh dreggen --tag v4 --step 0.02 --gpu-frac 0.4 --out ../v4f/object_mesh
bash work-rs-data2/objects/dreggen/paste3.sh v4f 0.02
