#!/bin/bash
# chain_c.sh   (night of 25 Dec 2026): after chain b: run 33 again (less memory), its mesh, checks and texture
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; PY=.venv/Scripts/python.exe; S=work-rs-data2/shipsdf; L=$S/chain_c.log; : > $L
log() { echo "$(date '+%H:%M:%S') $*" | tee -a $L; }
until grep -q "chain b done" $S/chain_b.log || [ -f $S/go_c ]; do sleep 5; done
log "run 33 starts"
$PY -u $(cat $S/run33.cmd) > $S/run33.out 2>&1
grep -Eq "^it +22000 " $S/run33.out || { log "run 33 FAILED"; tail -n 4 $S/run33.out | cut -c1-400 | tee -a $L; exit 1; }
log "run 33 trained: $(grep -E '^it +22000 ' $S/run33.out | cut -c1-100)"; cp -p $S/run33/model.pt $S/run33/model_22000.pt
RUN=run33 bash $S/run32_after.sh mesh > $S/run33_mesh.out 2>&1; log "mesh: $(grep -E '^mesh:|^wrote' $S/run33_mesh.out | tr '\n' ' ')"
$PY -u analysis/ship_points_check.py "run32=$S/run32/sdf_final.obj" "run33=$S/run33/sdf_final.obj" "RealityScan=work-rs-data2/ship-rs/v_base/ship_rs.obj" --photos 120 --csv $S/eval/points_check_b.csv > $S/eval/points_check_b.txt 2>&1; log "points check done"
$PY -u analysis/ship_views.py $S/eval/views_b1.jpg "run32=$S/run32/sdf_final.obj" "run33=$S/run33/sdf_final.obj" "RealityScan=work-rs-data2/ship-rs/v_base/ship_rs.obj" --areas lifeboat_bay,port_recess,stbd_bay,walk_port,walk_stbd,notch --n 1 --w 520 >> $L 2>&1
log "chain c: model and checks ready"
RUN=run33 bash $S/run32_after.sh texture > $S/run33_tex.out 2>&1; log "texture run 33: $(tail -n 2 $S/run33_tex.out | head -n 1 | cut -c1-200)"
log "chain c done"
