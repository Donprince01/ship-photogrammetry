#!/bin/bash
# run 36 = run 35 + pixels that show the sky straight through the ship no longer count as ship + bigger and finer detail tables; then its mesh (recesses exactly as trained), a finer mesh, checks
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; PY=.venv/Scripts/python.exe; S=work-rs-data2/shipsdf; RS=work-rs-data2/ship-rs; I=$S/run32_inputs; BA=work-rs-data2/control-mesh-ba13; log() { echo "$(date '+%H:%M:%S') $*"; }
log "run 36 starts"; $PY -u $(cat $S/run36.cmd) > $S/run36.out 2>&1
if grep -q "out of memory" $S/run36.out; then log "did not fit on the card: tables half as big, fewer rays"; sleep 5; $PY -u $(sed 's/--grow-geo 700,22/--grow-geo 700,21/; s/--grow-col 400,22/--grow-col 400,21/; s/--zone-rays 640/--zone-rays 512/' $S/run36.cmd) > $S/run36.out 2>&1; fi
grep -Eq "^it +40000 " $S/run36.out || { log "run 36 FAILED"; tail -n 4 $S/run36.out | cut -c1-400; exit 1; }
cp -p $S/run36/model.pt $S/run36/model_40000.pt; log "run 36 trained"
$PY tools_shipsdf.py mesh $BA $S/run36 --step 0.12 --name sdf_open --cp-clicks $I/clicks_sight_ba13.csv --open-box "$(cat $S/recess_boxes.txt)" > $S/run36_mesh.out 2>&1; log "mesh ready"
$PY -u tools_shipsdf_fine.py ship $S/run36 --base sdf_open --name sdf_open_fine --step .05 --gpu-frac 0.5 > $S/run36_fine.out 2>&1; log "fine mesh ready"
$PY -u analysis/ship_points_check.py "run35=$S/run35/sdf_open_fine.obj" "run36=$S/run36/sdf_open.obj" "run36 fine=$S/run36/sdf_open_fine.obj" "RealityScan=$RS/v_base/ship_rs.obj" --photos 120 --csv $S/eval/points_check_h.csv > $S/eval/points_check_h.txt 2>&1
CUDA_VISIBLE_DEVICES=-1 $PY -u analysis/ship_through_check.py run35=$S/run35/sdf_open_fine.obj run36=$S/run36/sdf_open_fine.obj RealityScan=$RS/v_base/ship_rs_nolid.npz > $S/eval/through_h.txt 2>&1
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3 $PY -u analysis/ship_ray_check.py run34=$S/run34 run35=$S/run35 run36=$S/run36 "run36 fine=$S/run36/sdf_open_fine.obj" "RealityScan=$RS/v_base/ship_rs.npz" > $S/eval/rays_h.txt 2>&1
log "run 36 model and checks ready"
