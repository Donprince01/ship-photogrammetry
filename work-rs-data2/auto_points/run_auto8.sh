#!/bin/bash
# automatic control points v8: same v5 boxes as v7 minus aft_deck / rear_aftwall / compass_top (no yield in v7: too few views from above),
# seeded from run 19 with seed photos not used in v1-v7 (--skip-seeds), skipping corners within 8 cm of the 843 points of auto_all21 (--known);
# GPU cap 0.06 because run 20 trains next to it
cd /c/Projects/Turva-Photogrammetry
A=work-rs-data2/auto_points
PYTHONPATH=. .venv/Scripts/python.exe -u tools_auto_points.py run19 $A/auto_v8.csv --seeds 14 --seed-pool 160 --corners 300 --max-rms 1.5 \
  --gpu-frac 0.06 --sheet $A/auto_v8_check.jpg --skip-seeds $A/seeds_used_v1_v7.txt --known $A/auto_all21.csv \
  --region wheelhouse:56,70,-10,10,18.5,23.5 --region bridge_wings:58,70,-10,10,18.5,22.5 \
  --region bridge_deck:42,58,-8.5,8.5,18.3,22.5 --region rear_faces:26,47,-9.5,9.5,9,22 --region rear_decks:26,47,-9,9,10,18.5 \
  --region aft_stbd:24,44,-10,-7,8,19 --region aft_port:24,44,7,10,8,19 --region heli_gap:66,76,-9,9,13,19.5 \
  --region port_side:44,68,7.5,10,10,19.5 --region stbd_side:44,68,-10,-7.5,10,19.5 \
  --region hull_stbd_aft:8,40,-10.6,-5.5,4.8,13.5 --region hull_stbd_mid:40,72,-10.6,-5.5,4.8,13.5 --region hull_stbd_fwd:72,96,-10.6,-4,4.8,15 \
  --region hull_port_aft:8,40,5.5,10.6,4.8,13.5 --region hull_port_mid:40,72,5.5,10.6,4.8,13.5 --region hull_port_fwd:72,96,4,10.6,4.8,15 \
  --region bow:92,100.5,-6,6,4.8,17.5 --region stern:0,8,-10.5,10.5,4.8,11 --region fc_sides:68,92,-9.5,9.5,13,17.6 > $A/auto_v8.log 2>&1
echo "v8 exit $? $(date)"
# new points (8 cm from the trained set and each other, 10 cm from the v3 test points) appended after the 843 of auto_all21
PYTHONPATH=. .venv/Scripts/python.exe -u $A/merge_append.py $A/auto_all22.csv $A/auto_all21.csv --test $A/auto_v3_new.csv $A/auto_v8.csv
awk -F, 'NR==1 {print; next} {split($1, a, " "); if (a[2] + 0 >= 843) print}' $A/auto_all22.csv > $A/auto_v8_new.csv
echo "auto8 done: $(($(wc -l < $A/auto_v8_new.csv) - 1)) new points $(date)"
