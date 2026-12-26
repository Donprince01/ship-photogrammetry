#!/bin/bash
# DREGGEN object run v4: final cameras (align4.json: lettering + 11,000 matched details, 227 photos), boom 1.0 m wide in the
# envelope, new part masks; the matched details and RealityScan's dense surface (rs3) as measured surface points
set -e
cd /c/Projects/Turva-Photogrammetry
export PYTHONPATH=.
PY=.venv/Scripts/python.exe
D=work-rs-data2/objects/dreggen
A="--align $D/align4.json --masks masks_parts4 --drop $D/drop_v3.txt"
echo "$(date +%T) train"
$PY tools_shipsdf_object.py train dreggen --tag v4 $A --points align4_tracks.npz,rs3/surface_points.npz --warm 900 --points-start 0 --iters 4000 --level-every 350 --images 32 --rays 64 --coarse 48 --up 12 --finest 1024 --log2T 20 --s-floor 15,90 --w-smooth 0.04 --smooth-r 0.025 --gpu-frac 0.4 "$@"
echo "$(date +%T) mesh"
$PY tools_shipsdf_object.py mesh dreggen --tag v4 --step 0.02 --gpu-frac 0.4
echo "$(date +%T) check"
$PY tools_shipsdf_object.py check dreggen --tag v4 $A --coarse 48 --up 12 --check-step 3 --gpu-frac 0.4
echo "$(date +%T) done"
