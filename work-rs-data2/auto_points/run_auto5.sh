#!/bin/bash
# automatic control points v5: every region again, seeded from run 17, more seed photos (14, from a pool of 80) and
# corners (250) than v4, so new places get points; one search only (GPU cap 0.06) because run 18 trains next to it
cd /c/Projects/Turva-Photogrammetry
A=work-rs-data2/auto_points
PYTHONPATH=. .venv/Scripts/python.exe -u tools_auto_points.py run17 $A/auto_v5.csv --seeds 14 --seed-pool 80 --corners 250 --max-rms 1.5 \
  --gpu-frac 0.06 --sheet $A/auto_v5_check.jpg \
  --region wheelhouse:56,70,-10,10,18.5,23.5 --region bridge_wings:58,70,-10,10,18.5,22.5 --region compass_top:55,70,-7.5,7.5,22.3,26 \
  --region bridge_deck:42,58,-8.5,8.5,18.3,22.5 --region rear_faces:26,47,-9.5,9.5,9,22 --region rear_decks:26,47,-9,9,10,18.5 \
  --region rear_aftwall:22,30,-9.5,9.5,7.9,17.5 --region aft_stbd:24,44,-10,-7,8,19 --region aft_port:24,44,7,10,8,19 \
  --region heli_gap:66,76,-9,9,13,19.5 --region aft_deck:2,26,-8,8,7.4,9.5 \
  --region port_side:44,68,7.5,10,10,19.5 --region stbd_side:44,68,-10,-7.5,10,19.5 \
  --region hull_stbd_aft:8,40,-10.6,-5.5,4.8,13.5 --region hull_stbd_mid:40,72,-10.6,-5.5,4.8,13.5 --region hull_stbd_fwd:72,96,-10.6,-4,4.8,15 \
  --region hull_port_aft:8,40,5.5,10.6,4.8,13.5 --region hull_port_mid:40,72,5.5,10.6,4.8,13.5 --region hull_port_fwd:72,96,4,10.6,4.8,15 \
  --region bow:92,100.5,-6,6,4.8,17.5 --region stern:0,8,-10.5,10.5,4.8,11 --region fc_sides:68,92,-9.5,9.5,13,17.6 > $A/auto_v5.log 2>&1
echo "v5 exit $? $(date)"
# new points (8 cm from the trained set and each other, 10 cm from the v3 test points) appended after the 388 of auto_all17
PYTHONPATH=. .venv/Scripts/python.exe -u $A/merge_append.py $A/auto_all19.csv $A/auto_all17.csv --test $A/auto_v3_new.csv $A/auto_v5.csv
awk -F, 'NR==1 {print; next} {split($1, a, " "); if (a[2] + 0 >= 388) print}' $A/auto_all19.csv > $A/auto_v5_new.csv
echo "auto5 done: $(($(wc -l < $A/auto_v5_new.csv) - 1)) new points $(date)"
