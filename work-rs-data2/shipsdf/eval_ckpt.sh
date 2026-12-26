#!/bin/bash
# eval_ckpt.sh <run> <tag> [step]: snapshot run/model.pt, extract a mesh, print accuracy + held-out outline numbers
cd /c/Projects/Turva-Photogrammetry
run=$1; tag=$2; step=${3:-0.15}; d=work-rs-data2/shipsdf/${run}_${tag}
mkdir -p $d && cp work-rs-data2/shipsdf/$run/model.pt $d/
PYTHONPATH=. .venv/Scripts/python.exe tools_shipsdf.py mesh work-rs-data2/control-mesh-ba12 $d --step $step 2>&1 | grep -E "mesh:|it |mirror"
shape=$d/sdf_mesh.obj; [ -f $d/sdf_mesh_straight.obj ] && shape=$d/sdf_mesh_straight.obj      # bend taken out: for control points, decks, hull
PYTHONPATH=. .venv/Scripts/python.exe tools_mesh_metrics.py work-rs-data2/control-mesh-ba12 $shape --label ${run}_${tag}
PYTHONPATH=. .venv/Scripts/python.exe tools_sil_eval.py work-rs-data2/control-mesh-ba12 $d/sdf_mesh.obj work-rs-data2/shipsdf/eval/sil_hold_${run}_${tag}.csv --zmin 4.7 --names work-rs-data2/shipsdf/holdout_clean_offboard.txt | tail -1
PYTHONPATH=. .venv/Scripts/python.exe tools_mesh_shade.py work-rs-data2/shipsdf/eval/shade_${run}_${tag}.jpg "${run} ${tag}=$d/sdf_mesh.obj" --samples 15000000 --views sternq,heli,side,aft
