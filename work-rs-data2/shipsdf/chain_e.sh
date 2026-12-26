#!/bin/bash
# chain_e.sh   (morning of 25 Dec 2026): run 34 = run 33 + the points matched for the weak areas (ship-points/p6) + open space proven by RealityScan's checked
# surface + starboard's own detail on the compass deck too; its mesh, checks and texture; then the rest of chain d with run 34 as the ship around the parts
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; PY=.venv/Scripts/python.exe; S=work-rs-data2/shipsdf; L=$S/chain_e.log; : > $L
log() { echo "$(date '+%H:%M:%S') $*" | tee -a $L; }
log "run 34 starts"
$PY -u $(cat $S/run34.cmd) > $S/run34.out 2>&1
grep -Eq "^it +27500 " $S/run34.out || { log "run 34 FAILED"; tail -n 4 $S/run34.out | cut -c1-400 | tee -a $L; exit 1; }
log "run 34 trained: $(grep -E '^it +27500 ' $S/run34.out | cut -c1-100)"; cp -p $S/run34/model.pt $S/run34/model_27500.pt
RUN=run34 bash $S/run32_after.sh mesh > $S/run34_mesh.out 2>&1; log "mesh: $(grep -E '^mesh:|^wrote' $S/run34_mesh.out | tr '\n' ' ')"
$PY -u analysis/ship_points_check.py "run33=$S/run33/sdf_final.obj" "run34=$S/run34/sdf_final.obj" "RealityScan=work-rs-data2/ship-rs/v_base/ship_rs.obj" --photos 120 --csv $S/eval/points_check_c.csv > $S/eval/points_check_c.txt 2>&1; log "points check done"
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=8 $PY -u analysis/ship_openings.py $S/eval/openings_c.jpg run33=$S/run33 run34=$S/run34 RealityScan=work-rs-data2/ship-rs/v_base/ship_rs_nolid.npz > $S/eval/openings_c.txt 2>&1
$PY -u analysis/ship_views.py $S/eval/views_c1.jpg "run33=$S/run33/sdf_final.obj" "run34=$S/run34/sdf_final.obj" "RealityScan=work-rs-data2/ship-rs/v_base/ship_rs.obj" --areas lifeboat_bay,port_recess,stbd_bay,walk_port,walk_stbd,notch --n 1 --w 520 >> $L 2>&1
log "chain e: model and checks ready"
RUN=run34 bash $S/run32_after.sh texture > $S/run34_tex.out 2>&1; log "texture run 34: $(tail -n 2 $S/run34_tex.out | head -n 1 | cut -c1-200)"
log "chain e done"
SHIP=run34 exec bash $S/chain_f.sh
