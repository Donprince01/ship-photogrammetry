#!/bin/bash
# finalize10.sh <run>: finalize.sh plus cave checks, hull batten, close-ups against run9 (filled) and Rhino sections
cd /c/Projects/Turva-Photogrammetry
run=${1:-run10}; d=work-rs-data2/shipsdf/$run; E=work-rs-data2/shipsdf/eval
S=/c/Projects/Turva-Photogrammetry/scratch
work-rs-data2/shipsdf/finalize.sh $run
PYTHONPATH=. .venv/Scripts/python.exe work-rs-data2/shipsdf/hull_batten.py $d sdf_final_straight.obj
PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/shipsdf/diag_caves.py $d
for m in work-rs-data2/shipsdf/run9/sdf_final_vis.obj $d/sdf_final.obj; do
  PYTHONPATH=. .venv/Scripts/python.exe -u $S/closeup.py $m $S/closeup_$(basename $(dirname $m))_$(basename $m .obj).jpg \
    "92,-14,30:68,0,16:30" "76,-4,48:68,0,16:30" "14,-12,16:40,0,12:30" "40,-30,30:44,0,12:30" "10,-5,14:45,0,12:35:42,104" "100,-4,20:60,0,16:35:0,60" | tail -1
done
PYTHONPATH=. .venv/Scripts/python.exe -u tools_shipsdf_sections.py $d/sdf_final_straight.obj work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json $d/sections --layer ShipSDF::${run}_sections --sheer-max 17600
echo "finalize10 done"
