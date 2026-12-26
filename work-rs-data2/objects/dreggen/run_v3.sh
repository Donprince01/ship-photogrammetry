#!/bin/bash
# DREGGEN object run v3: cameras corrected at the crane (align.json, 203 photos), masks per part, envelope (object.json).
# Dropped: a boathouse in front (C-kt 0058), a pillar passing in front (kzPV 0038-0040)
set -e
cd /c/Projects/Turva-Photogrammetry
export PYTHONPATH=.
PY=.venv/Scripts/python.exe
D=work-rs-data2/objects/dreggen
A="--align $D/align.json --masks masks_parts --drop $D/drop_v3.txt"
echo "$(date +%T) train"
$PY tools_shipsdf_object.py train dreggen --tag v3 $A --iters 7000 --images 32 --rays 64 --coarse 48 --up 12 --finest 1024 --log2T 20 --s-floor 10,80 --w-smooth 0.04 --smooth-r 0.025 --gpu-frac 0.4
echo "$(date +%T) mesh"
$PY tools_shipsdf_object.py mesh dreggen --tag v3 --step 0.02 --gpu-frac 0.4
echo "$(date +%T) check"
$PY tools_shipsdf_object.py check dreggen --tag v3 $A --coarse 48 --up 12 --check-step 3 --gpu-frac 0.4
echo "$(date +%T) done"
