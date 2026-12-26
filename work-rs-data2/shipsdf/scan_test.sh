#!/bin/bash
# the matched points as laser scans next to the photos: three small RealityScan models of the port side amidships, in the gap when the fine mesh of run 35 is thinned on the processor and the card is free
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; PY=.venv/Scripts/python.exe; S=work-rs-data2/shipsdf; R=work-rs-data2/ship-rs; log() { echo "$(date '+%H:%M:%S') $*"; }; B="26 46.6 2.5 9.8 6.9 16.6"; FAR="--set mvsMaxSampleDistanceLaserScan=3000"
until grep -q "pieces:" $S/run35_fine.out 2>/dev/null || grep -q "FAILED\|run 35 trained" $S/hooks/before_texture_2_run35.log 2>/dev/null; do sleep 5; done
if ! grep -q FAILED $S/hooks/before_texture_2_run35.log; then until grep -q "pieces:" $S/run35_fine.out 2>/dev/null; do sleep 3; done; fi
log "test starts"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
one() { rm -rf $R/$1; $PY -u tools_ship_rs_depth.py run --tag $1 --project $2 --plain --box $B $FAR $3 && $PY -u tools_ship_rs.py take --tag $1; }
one uS1 s3 ""; one uS2 s3 "--set mvsDefaultGroupingFactor=3"; one uS3 s1 ""; one uS4 s2 ""
log "test done"
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=6 $PY -u analysis/ship_points_check.py "photos=$R/uA/ship_rs.obj" "near scans=$R/uS1/ship_rs.obj" "near strong=$R/uS2/ship_rs.obj" "all scans=$R/uS3/ship_rs.obj" "near 8cm=$R/uS4/ship_rs.obj" --photos 80 --plating "" --dev cpu > $S/eval/scan_test.txt 2>&1
log "checked"
