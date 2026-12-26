#!/bin/bash
# DREGGEN object run v2: v1 settings, 54 bad-mask photos left out (drop_v2.txt), then the per-photo IoU check and the mesh (1.5 cm)
set -e
cd /c/Projects/Turva-Photogrammetry
export PYTHONPATH=.
PY=.venv/Scripts/python.exe
echo "$(date +%T) train"
$PY tools_shipsdf_object.py train dreggen --tag v2 --drop work-rs-data2/objects/dreggen/drop_v2.txt --iters 10000 --images 32 --rays 64 --finest 1024 --log2T 20 --s-floor 10,80 --gpu-frac 0.4
echo "$(date +%T) check"
$PY tools_shipsdf_object.py check dreggen --tag v2 --check-step 2 --gpu-frac 0.4
echo "$(date +%T) mesh"
$PY tools_shipsdf_object.py mesh dreggen --tag v2 --step 0.015 --gpu-frac 0.4
echo "$(date +%T) done"
