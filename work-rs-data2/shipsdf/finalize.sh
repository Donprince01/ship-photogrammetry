#!/bin/bash
# finalize.sh <run> [step]: final mesh, scores, comparison images, Rhino file for a finished run
cd /c/Projects/Turva-Photogrammetry
run=$1; step=${2:-0.12}; d=work-rs-data2/shipsdf/$run; E=work-rs-data2/shipsdf/eval
BA=${SHIPSDF_BA:-work-rs-data2/control-mesh-ba12}   # camera set (tools_sym_ba.py writes others)
S=/c/Projects/Turva-Photogrammetry/scratch
PYTHONPATH=. .venv/Scripts/python.exe tools_shipsdf.py mesh $BA $d --step $step --name sdf_final $SHIPSDF_MESH_ARGS   # e.g. --cp-clicks <filtered copy> (run28)
shape=$d/sdf_final.obj; m=sdf_final; [ -f $d/sdf_final_straight.obj ] && { shape=$d/sdf_final_straight.obj; m=sdf_final_straight; }   # bend taken out: shape scores + Rhino
PYTHONPATH=. .venv/Scripts/python.exe tools_mesh_metrics.py $BA $shape --label ${run}_final
PYTHONPATH=. .venv/Scripts/python.exe tools_sil_eval.py $BA $d/sdf_final.obj $E/silclean_${run}_final.csv --zmin 4.7 --names work-rs-data2/shipsdf/holdout_clean_offboard.txt | tail -1
PYTHONPATH=. .venv/Scripts/python.exe tools_mesh_shade.py $E/compare_rs_vs_${run}.jpg "RealityScan BA12=work-rs-data2/control-mesh-ba12/realityscan/export/turva-rs.obj:yup" "ShipSDF ${run}=$d/sdf_final.obj" --samples 20000000 --views sternq,heli,side,aft
head -8 work-rs-data2/shipsdf/holdout_clean_offboard.txt > $S/hold8.txt
PYTHONPATH=. .venv/Scripts/python.exe $S/sil_overlay.py $BA $d/sdf_final.obj 0 $S/hold8.txt $E/heldout_${run}.jpg 8
PYTHONPATH=. .venv/Scripts/python.exe tools_shipsdf_rhino.py $d work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json --mesh $m --layer ShipSDF::${run}_own_reconstruction --name "ShipSDF ${run} (own reconstruction, BA12 cameras, vertex colours)" --no-send
