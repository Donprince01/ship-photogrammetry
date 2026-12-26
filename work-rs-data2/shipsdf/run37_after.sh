#!/bin/bash
# run37_after.sh <file that gets "exit" when training ends>    run 37 as trained: mesh, finer mesh, then photo texture (card) and checks (processor) side by side
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; S=work-rs-data2/shipsdf; R=run37; PY=.venv/Scripts/python.exe; E=$S/eval; RS=work-rs-data2/ship-rs; L=$S/run37_inputs/after.log
log() { echo "$(date '+%H:%M:%S') $*" >> $L; }
until grep -q "^exit" "$1"; do sleep 15; done; log "training ended: $(grep '^exit' "$1")"; grep -q "^exit 0" "$1" || exit 1; sleep 5
$PY tools_shipsdf.py mesh work-rs-data2/control-mesh-ba13 $S/$R --step 0.12 --name sdf_open --cp-clicks $S/run32_inputs/clicks_sight_ba13.csv --open-box "$(cat $S/recess_boxes.txt)" > $S/${R}_mesh.out 2>&1 || { log "mesh FAILED"; exit 1; }; log "mesh done"
$PY -u tools_shipsdf_fine.py ship $S/$R --base sdf_open --name sdf_open_fine --gpu-frac 0.5 > $S/${R}_fine.out 2>&1 || { log "fine mesh FAILED"; exit 1; }; log "fine mesh done"
( CUDA_VISIBLE_DEVICES=-1 DENSE=dense2 bash $S/run37_inputs/check_test.sh "run 35=$S/run35" "run 36=$S/run36" "run 37=$S/run37" > $S/run37_inputs/check_a.txt 2>&1
  CUDA_VISIBLE_DEVICES=-1 nice -n 5 $PY analysis/ship_through_check.py "run36=$S/run36/sdf_open_fine.npz" "run37=$S/run37/sdf_open_fine.npz" > $S/run37_inputs/check_through.txt 2>&1
  CUDA_VISIBLE_DEVICES=-1 nice -n 5 $PY $S/run37_inputs/side_profile.py "run 36=$S/run36" "run 37=$S/run37" > $S/run37_inputs/check_doors.txt 2>&1
  CUDA_VISIBLE_DEVICES=-1 nice -n 5 $PY -u analysis/ship_points_check.py "run36 fine=$S/run36/sdf_open_fine.obj" "run37 fine=$S/run37/sdf_open_fine.obj" --photos 120 --dev cpu --csv $E/points_check_37.csv > $S/run37_inputs/check_points.txt 2>&1; log "checks done" ) &
echo run37 > $S/best_ship.txt; RUN=run37 GF=0.48 bash $S/run32_after.sh texture sdf_open_fine > $S/${R}_tex.out 2>&1; log "texture: $(tail -n 2 $S/${R}_tex.out | head -n 1 | cut -c1-200)"
wait; log "all done"
