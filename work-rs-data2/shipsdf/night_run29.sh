#!/bin/bash
# night_run29.sh (2026-12-20 04:2x). run29 = run28 settings, but
#   * photo trust v4 again: v5 (29 stern-misfit photos dropped) did not widen the stern and probably cost 79/80
#     (run28: network 0.1 cm from them, mesh 35 cm off);
#   * new --cp-solid 3,7: the stern bumper edge points sit on a solid body; the segment from each point to the prior's
#     solid (0.95 m inward) must be solid. Until now the field only touched zero there and the mesh stayed ~40 cm inside.
# Then night_29_30_post.sh run29.
cd /c/Projects/Turva-Photogrammetry
D=work-rs-data2/shipsdf; PY=.venv/Scripts/python.exe
log() { echo "$(date '+%a %H:%M:%S') $*"; }
log "run29 training"
PYTHONPATH=. $PY -u $(cat $D/run29.cmd) > $D/run29.out 2>&1
grep -q "^it  16000 " $D/run29.out || { log "run29 failed"; tail -n 5 $D/run29.out; log "run29 done"; exit 1; }
bash $D/night_29_30_post.sh run29
log "run29 done"
