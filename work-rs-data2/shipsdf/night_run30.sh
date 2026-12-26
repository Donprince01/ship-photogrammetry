#!/bin/bash
# night_run30.sh (2026-12-20, second version 04:5x). Waits until run29 is done (night_run29.log), then 15 minutes (time to
# look at run29 and change run30.cmd; touch run30.go to start at once; while run30.hold exists it keeps waiting).
# Before training it runs a 100-step smoke test (log lines come at step 1 and every 100) of run30.cmd with the new terms on from step 0 (the --cp-air code is new
# and could not be tested on the GPU while run29 trained). If the smoke test or the first 2100 steps of run30 fail, it
# trains run30_fallback.cmd instead (a plain repeat of run29). Then night_29_30_post.sh run30.
cd /c/Projects/Turva-Photogrammetry
D=work-rs-data2/shipsdf; PY=.venv/Scripts/python.exe
SM=/c/Projects/Turva-Photogrammetry/scratch/smoke_run30
log() { echo "$(date '+%a %H:%M:%S') $*"; }
opts() { grep -o -- '--trust [^ ]*\|--cp-solid [^ ]*\|--cp-air [^ ]*' $1 | tr '\n' ' '; }
until grep -q "run29 done" $D/night_run29.log 2>/dev/null; do sleep 60; done
for i in $(seq 1 15); do [ -f $D/run30.go ] && break; sleep 60; done
while [ -f $D/run30.hold ]; do sleep 30; done
[ -f $D/run30.cmd ] || { log "no run30.cmd: run30 skipped"; exit 0; }
CMD=$D/run30.cmd
if grep -q -- "--cp-air " $CMD; then
  rm -rf $SM
  PYTHONPATH=. $PY -u $(sed -e "s|work-rs-data2/shipsdf/run30 |C:/Projects/Turva-Photogrammetry/scratch/smoke_run30 |" $CMD) \
    --iters 100 --cp-air-start 0 --cp-solid-start 0 > $D/run30_smoke.out 2>&1
  if grep -q "^it    100 " $D/run30_smoke.out; then
    log "smoke test passed: $(grep '^it    100 ' $D/run30_smoke.out | grep -o 'cpsolid [0-9.]*  cpair [0-9.]*')"
  else
    log "smoke test FAILED: $(grep -v Warning $D/run30_smoke.out | tail -n 2 | tr '\n' ' ')"; CMD=$D/run30_fallback.cmd
  fi
  rm -rf $SM
fi
log "run30 training ($CMD): $(opts $CMD)"
PYTHONPATH=. $PY -u $(cat $CMD) > $D/run30.out 2>&1
if ! grep -q "^it  16000 " $D/run30.out; then
  log "run30 failed: $(grep -v Warning $D/run30.out | tail -n 2 | tr '\n' ' ')"
  if [ "$CMD" = "$D/run30.cmd" ] && ! grep -q "^it   2100 " $D/run30.out && [ -f $D/run30_fallback.cmd ]; then
    mv $D/run30.out $D/run30_failed.out; CMD=$D/run30_fallback.cmd
    log "run30 again without the new term ($CMD): $(opts $CMD)"
    PYTHONPATH=. $PY -u $(cat $CMD) > $D/run30.out 2>&1
    grep -q "^it  16000 " $D/run30.out || { log "run30 failed again: $(grep -v Warning $D/run30.out | tail -n 2 | tr '\n' ' ')"; exit 1; }
  else
    exit 1
  fi
fi
bash $D/night_29_30_post.sh run30
log "run30 done"
