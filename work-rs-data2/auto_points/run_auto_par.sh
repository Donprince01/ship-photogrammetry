#!/bin/bash
# run_auto_par.sh <ver> <seed_run> <skip_seeds.txt> <base_all.csv> <out_all.csv>
# Automatic control points, search version <ver>, in 3 processes side by side (the search is CPU-bound: one process uses
# about 3 of 16 CPU threads and 13 % of the GPU), so only run it while nothing trains. Same boxes as v8/v9 minus the stern
# (0 points in v8), more seed candidates (--seed-pool 240) and corners (400) per seed photo. New points (8 cm from the base
# and each other, 10 cm from the v3 test points) are appended after the base by merge_append.py (labels stay stable).
cd /c/Projects/Turva-Photogrammetry
V=$1; SEED=$2; SKIP=$3; BASE=$4; OUT=$5
A=work-rs-data2/auto_points
G1="--region rear_faces:26,47,-9.5,9.5,9,22 --region wheelhouse:56,70,-10,10,18.5,23.5 --region bridge_wings:58,70,-10,10,18.5,22.5 \
 --region port_side:44,68,7.5,10,10,19.5 --region heli_gap:66,76,-9,9,13,19.5 --region hull_stbd_fwd:72,96,-10.6,-4,4.8,15 \
 --region bow:92,100.5,-6,6,4.8,17.5"
G2="--region hull_stbd_aft:8,40,-10.6,-5.5,4.8,13.5 --region bridge_deck:42,58,-8.5,8.5,18.3,22.5 --region hull_port_aft:8,40,5.5,10.6,4.8,13.5 \
 --region hull_port_mid:40,72,5.5,10.6,4.8,13.5 --region fc_sides:68,92,-9.5,9.5,13,17.6 --region hull_port_fwd:72,96,4,10.6,4.8,15"
G3="--region aft_stbd:24,44,-10,-7,8,19 --region rear_decks:26,47,-9,9,10,18.5 --region aft_port:24,44,7,10,8,19 \
 --region stbd_side:44,68,-10,-7.5,10,19.5 --region hull_stbd_mid:40,72,-10.6,-5.5,4.8,13.5"
echo "v$V search from $SEED, 3 processes, start $(date)"
k=0
for G in "$G1" "$G2" "$G3"; do
  k=$((k + 1))
  PYTHONPATH=. .venv/Scripts/python.exe -u tools_auto_points.py $SEED $A/auto_v${V}_g$k.csv --seeds 14 --seed-pool 240 --corners 400 \
    --max-rms 1.5 --gpu-frac 0.12 --sheet $A/auto_v${V}_g${k}_check.jpg --skip-seeds $SKIP --known $BASE $G > $A/auto_v${V}_g$k.log 2>&1 &
  sleep 20
done
wait
echo "v$V searches finished $(date)"
NEW=""
for k in 1 2 3; do
  if [ -s $A/auto_v${V}_g$k.csv ]; then NEW="$NEW $A/auto_v${V}_g$k.csv"; else echo "group $k wrote no points"; tail -n 3 $A/auto_v${V}_g$k.log; fi
done
[ -n "$NEW" ] || { echo "v$V: no points at all"; exit 1; }
N0=$(awk -F, 'NR > 1 {split($1, a, " "); if (a[2] + 0 > m) m = a[2] + 0} END {print m + 1}' $BASE)
PYTHONPATH=. .venv/Scripts/python.exe -u $A/merge_append.py $OUT $BASE --test $A/auto_v3_new.csv $NEW
awk -F, -v n0=$N0 'NR==1 {print; next} {split($1, a, " "); if (a[2] + 0 >= n0) print}' $OUT > $A/auto_v${V}_new.csv
echo "auto$V done: $(($(wc -l < $A/auto_v${V}_new.csv) - 1)) new points $(date)"
