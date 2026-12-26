#!/bin/bash
# chain_b.sh   (night of 25 Dec 2026): run 33 (recesses from points), its mesh and checks, RealityScan runs of the six parts, textures of the RealityScan ship and run 33
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; PY=.venv/Scripts/python.exe; S=work-rs-data2/shipsdf; L=$S/chain_b.log; : > $L
log() { echo "$(date '+%H:%M:%S') $*" | tee -a $L; }
while [ "$(date +%H%M)" -lt 0436 ] || [ -f $S/hold_b ]; do sleep 5; done                # the graphics card is in use until then
log "run 33 starts"
$PY -u $(cat $S/run33.cmd) > $S/run33.out 2>&1
if grep -Eq "^it +22000 " $S/run33.out; then log "run 33 trained: $(grep -E '^it +22000 ' $S/run33.out | cut -c1-100)"
  RUN=run33 bash $S/run32_after.sh mesh > $S/run33_mesh.out 2>&1; log "mesh: $(grep -E '^mesh:|^wrote' $S/run33_mesh.out | tr '\n' ' ')"
  $PY -u analysis/ship_points_check.py "run32=$S/run32/sdf_final.obj" "run33=$S/run33/sdf_final.obj" "RealityScan=work-rs-data2/ship-rs/v_base/ship_rs.obj" --photos 120 --csv $S/eval/points_check_b.csv > $S/eval/points_check_b.txt 2>&1; log "points check done"
  $PY -u analysis/ship_views.py $S/eval/views_b1.jpg "run32=$S/run32/sdf_final.obj" "run33=$S/run33/sdf_final.obj" "RealityScan=work-rs-data2/ship-rs/v_base/ship_rs.obj" --areas lifeboat_bay,port_recess,stbd_bay,walk_port,walk_stbd,notch --n 1 --w 520 >> $L 2>&1
else log "run 33 FAILED"; tail -n 4 $S/run33.out | cut -c1-400 | tee -a $L; fi
for o in lifeboat port_crane fc_crane blue_boat davit_stbd davit_port; do bash work-rs-data2/objects/part.sh $o rs > work-rs-data2/objects/$o/rsp1.log 2>&1; log "RealityScan $o: $(grep -h 'photos of\|wrote' work-rs-data2/objects/$o/rsp1.log | cut -c10-150 | tr '\n' ';')"; done
bash $S/tex_rs.sh v_base ShipSDF::realityscan_points_photo_texture > work-rs-data2/ship-rs/v_base/texture.log 2>&1; log "texture RealityScan: $(tail -n 1 work-rs-data2/ship-rs/v_base/texture.log | cut -c1-200)"
[ -f $S/run33/sdf_final.obj ] && { RUN=run33 bash $S/run32_after.sh texture > $S/run33_tex.out 2>&1; log "texture run 33: $(tail -n 2 $S/run33_tex.out | head -n 1 | cut -c1-200)"; }
log "chain b done"
