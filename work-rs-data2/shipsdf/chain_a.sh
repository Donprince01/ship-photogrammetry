#!/bin/bash
# chain_a.sh <pid> <pid>   (night of 25 Dec 2026): when run 32's training has ended: new trainer in place, run 32's mesh, the whole ship in RealityScan
# (user's request: lots of extra points, recesses untouched) with a few settings, all checked against held-back points, then masks of the parts
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; PY=.venv/Scripts/python.exe; S=work-rs-data2/shipsdf; L=$S/chain_a.log; : > $L
log() { echo "$(date '+%H:%M:%S') $*" | tee -a $L; }
for p in "$@"; do while tasklist //FI "PID eq $p" 2>/dev/null | grep -q " $p "; do sleep 8; done; done
grep -Eq "^it +16000 " $S/run32.out || { log "run 32 did not reach step 16000"; tail -n 3 $S/run32.out | cut -c1-300 | tee -a $L; exit 1; }
log "run 32 trained: $(grep -E '^it +16000 ' $S/run32.out | cut -c1-120)"
if [ -f tools_shipsdf_next.py ]; then mkdir -p /c/Projects/Archive/turva_tools_20261225; cp -p tools_shipsdf.py /c/Projects/Archive/turva_tools_20261225/tools_shipsdf_run32.py; mv tools_shipsdf_next.py tools_shipsdf.py; $PY -m py_compile tools_shipsdf.py && log "new trainer in place"; fi
cp -p $S/run32/model.pt $S/run32/model_16000.pt
bash $S/run32_after.sh mesh > $S/run32_mesh.out 2>&1; log "mesh: $(grep -E '^mesh:|^wrote' $S/run32_mesh.out | tr '\n' ' ')"
bash work-rs-data2/ship-rs/variants.sh base calm contrast margin nopoints >> $L 2>&1
M=""; for v in base calm contrast margin nopoints; do [ -f work-rs-data2/ship-rs/v_$v/ship_rs.obj ] && M="$M $v=work-rs-data2/ship-rs/v_$v/ship_rs.obj"; done
$PY -u analysis/ship_points_check.py "run31=$S/run31/sdf_final.obj@run31" "run32=$S/run32/sdf_final.obj" $M --photos 120 --csv $S/eval/points_check_a.csv > $S/eval/points_check_a.txt 2>&1; log "points check done"
$PY -u analysis/ship_views.py $S/eval/views_a1.jpg "run31=$S/run31/sdf_final.obj@run31" "run32=$S/run32/sdf_final.obj" $(echo $M | tr ' ' '\n' | grep -E "^(base|calm|contrast)=") --areas lifeboat_bay,port_recess,stbd_bay,walk_port,walk_stbd,notch --n 1 --w 400 >> $L 2>&1
for o in port_crane fc_crane davit_stbd davit_port lifeboat blue_boat; do bash work-rs-data2/objects/part.sh $o masks > work-rs-data2/objects/$o/masks_auto.log 2>&1; log "masks $o: $(tail -n 2 work-rs-data2/objects/$o/masks_auto.log | head -n 1 | cut -c1-200)"; done
log "chain a done"
