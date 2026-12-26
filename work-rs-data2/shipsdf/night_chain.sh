#!/bin/bash
# night_chain.sh (2026-12-19): keeps the GPU busy while the user sleeps.
#  1. after the v9 search: run22 (run21 settings + auto_all23_train.csv), after_run22.sh run21, run22 into Rhino (hidden layers)
#  2. v10 = 3 parallel point searches seeded from run22 -> auto_all24.csv; run23 = run22 settings + auto_all24_train.csv; checks; Rhino
#  3. v11 from run23 -> auto_all25.csv; run24; checks; Rhino
# Every training set leaves out the index % 5 == 0 points of the searches from v9 on (held_vN.csv = test sets) and auto 595.
# Searches run only between trainings (next to training they slowed it by 35-67 %).
cd /c/Projects/Turva-Photogrammetry
D=work-rs-data2/shipsdf; A=work-rs-data2/auto_points
SP=/c/Projects/Turva-Photogrammetry/scratch
PY=.venv/Scripts/python.exe
log() { echo "$(date '+%a %H:%M:%S') $*"; }
seeds_of() { grep -ohE '^  [^ :]+\.(jpg|jpeg|png|JPG): [0-9]+ corners' "$@" | sed -E 's/^  ([^:]+): .*/\1/' | sort -u; }
next_idx() { awk -F, 'NR > 1 {split($1, a, " "); if (a[2] + 0 > m) m = a[2] + 0} END {print m + 1}' $1; }

log "waiting for the v9 search"
until grep -q "^auto9 done" $A/run_auto9.out 2>/dev/null; do sleep 30; done
[ -s $A/auto_all23.csv ] || { log "v9 merge failed: no auto_all23.csv"; exit 1; }
log "v9 search done: $(grep '^auto9 done' $A/run_auto9.out)"
{ cat $A/seeds_used_v1_v8.txt; seeds_of $A/auto_v9.log; } | sort -u > $A/seeds_used_v1_v9.txt
bash $A/make_train23.sh
log "run22 training"
PYTHONPATH=. $PY -u $(cat $D/run22_final.cmd) > $D/run22.out 2>&1
grep -q "^it  16000 " $D/run22.out || { log "run22 failed"; tail -n 5 $D/run22.out; exit 1; }
bash $D/after_run22.sh run21 > $D/after_run22.out 2>&1
log "run22 checks done"
bash $D/rhino_add_hidden.sh run22
log "run22 in Rhino (hidden)"

round() {   # round <ver> <seed_run> <base_all.csv> <out_all.csv> <run> <seed_run_train.csv> [older held csv ...]
  local V=$1 SEED=$2 BASE=$3 OUT=$4 RUN=$5 PTRAIN=$6; shift 6
  local N0; N0=$(next_idx $BASE)
  log "v$V search from $SEED"
  bash $A/run_auto_par.sh $V $SEED $A/seeds_used_v1_v$((V - 1)).txt $BASE $OUT > $A/run_auto$V.out 2>&1
  grep -q "^auto$V done" $A/run_auto$V.out && [ -s $OUT ] || { log "v$V search failed"; tail -n 5 $A/run_auto$V.out; return 1; }
  { cat $A/seeds_used_v1_v$((V - 1)).txt; seeds_of $A/auto_v${V}_g*.log; } | sort -u > $A/seeds_used_v1_v$V.txt
  local N1 TRAIN; N1=$(next_idx $OUT); TRAIN=$A/$(basename $OUT .csv)_train.csv
  awk -F, 'NR==1 {print; next} {split($1, a, " "); n = a[2] + 0; if (!(n >= 989 && n % 5 == 0) && n != 595) print}' $OUT > $TRAIN
  awk -F, -v lo=$N0 -v hi=$N1 'NR==1 {print; next} {split($1, a, " "); n = a[2] + 0; if (n >= lo && n < hi && n % 5 == 0) print}' $OUT > $A/held_v$V.csv
  cp $A/held_v$V.csv $SP/held_v$V.csv
  log "v$V: $((N1 - N0)) new points; $RUN trains on $(($(wc -l < $TRAIN) - 1)); held_v$V $(($(wc -l < $A/held_v$V.csv) - 1))"
  sed -e "s#work-rs-data2/shipsdf/run22 #work-rs-data2/shipsdf/$RUN #" -e "s#--points-extra [^ ]*#--points-extra $TRAIN#" $D/run22_final.cmd > $D/$RUN.cmd
  log "$RUN training"
  PYTHONPATH=. $PY -u $(cat $D/$RUN.cmd) > $D/$RUN.out 2>&1
  grep -q "^it  16000 " $D/$RUN.out || { log "$RUN failed"; tail -n 5 $D/$RUN.out; return 1; }
  bash $D/after_run_gen.sh $RUN $TRAIN $SEED $PTRAIN $A/held_v$V.csv "$@" > $D/after_$RUN.out 2>&1
  log "$RUN checks done"
  bash $D/rhino_add_hidden.sh $RUN
  log "$RUN in Rhino (hidden)"
}
round 10 run22 $A/auto_all23.csv $A/auto_all24.csv run23 $A/auto_all23_train.csv $A/held_v9.csv || exit 1
round 11 run23 $A/auto_all24.csv $A/auto_all25.csv run24 $A/auto_all24_train.csv $A/held_v10.csv $A/held_v9.csv || exit 1
log "night chain done"
