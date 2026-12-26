#!/bin/bash
# automatic control points v6: denser search in the weak areas only (bridge deck house, wheelhouse, compass deck,
# rear superstructure, heli gap, aft deck), split into smaller boxes so each box gets its own best seed photos and more
# corners (400) land in it; seeded from run 17, GPU cap 0.06 because run 18 / run 19 train next to it
cd /c/Projects/Turva-Photogrammetry
A=work-rs-data2/auto_points
PYTHONPATH=. .venv/Scripts/python.exe -u tools_auto_points.py run17 $A/auto_v6.csv --seeds 14 --seed-pool 80 --corners 400 --max-rms 1.5 \
  --gpu-frac 0.06 --sheet $A/auto_v6_check.jpg \
  --region bd_aftwall:47,52,-8.5,8.5,18.3,23 --region bd_stbd:50,58,-9,-4,18.3,23 --region bd_port:50,58,4,9,18.3,23 \
  --region bd_low:42,50,-8.5,8.5,18.3,21 --region wh_stbd:56,70,-10,-3,18.5,23.5 --region wh_port:56,70,3,10,18.5,23.5 \
  --region wh_front:64,70,-7,7,18.5,23.5 --region compass_top:55,70,-7.5,7.5,22.3,26 \
  --region rf_stbd:26,47,-9.5,-4,9,22 --region rf_port:26,47,4,9.5,9,22 --region rf_top:26,47,-6,6,16,22 \
  --region heli_gap:66,76,-9,9,13,19.5 --region rear_aftwall:22,30,-9.5,9.5,7.9,17.5 --region aft_deck:2,26,-8,8,7.4,9.5 > $A/auto_v6.log 2>&1
echo "v6 exit $? $(date)"
# new points (8 cm from the trained set and each other, 10 cm from the v3 test points) appended after the 588 of auto_all19
PYTHONPATH=. .venv/Scripts/python.exe -u $A/merge_append.py $A/auto_all20.csv $A/auto_all19.csv --test $A/auto_v3_new.csv $A/auto_v6.csv
awk -F, 'NR==1 {print; next} {split($1, a, " "); if (a[2] + 0 >= 588) print}' $A/auto_all20.csv > $A/auto_v6_new.csv
echo "auto6 done: $(($(wc -l < $A/auto_v6_new.csv) - 1)) new points $(date)"
