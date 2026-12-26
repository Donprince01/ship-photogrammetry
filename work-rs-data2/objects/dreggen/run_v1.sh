#!/bin/bash
# DREGGEN object run v1: train on the SAM masks, then the per-photo IoU check and the mesh (1.5 cm)
set -e
cd /c/Projects/Turva-Photogrammetry
export PYTHONPATH=.
PY=.venv/Scripts/python.exe
echo "$(date +%T) train"
$PY tools_shipsdf_object.py train dreggen --tag v1 --iters 10000 --images 32 --rays 64 --finest 1024 --log2T 20 --s-floor 10,80 --gpu-frac 0.4
echo "$(date +%T) check"
$PY tools_shipsdf_object.py check dreggen --tag v1 --check-step 2 --gpu-frac 0.4
echo "$(date +%T) mesh"
$PY tools_shipsdf_object.py mesh dreggen --tag v1 --step 0.015 --gpu-frac 0.4
echo "$(date +%T) done"
