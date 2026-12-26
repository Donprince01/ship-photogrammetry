#!/bin/bash
# training set of the final run 22: every point of auto_all23 except the v9 points with index % 5 == 0 (kept back as an independent test, held_v9.csv)
# and auto 595 (bd_low: on a railing post in the photo crops, only 6 photos / 3 shots; run21 -31 cm)
cd /c/Projects/Turva-Photogrammetry
A=work-rs-data2/auto_points; SP=/c/Projects/Turva-Photogrammetry/scratch
awk -F, 'NR==1 {print; next} {split($1, a, " "); n = a[2] + 0; if (!(n >= 989 && n % 5 == 0) && n != 595) print}' $A/auto_all23.csv > $A/auto_all23_train.csv
awk -F, 'NR==1 {print; next} {split($1, a, " "); n = a[2] + 0; if (n >= 989 && n % 5 == 0) print}' $A/auto_all23.csv > $A/held_v9.csv
cp $A/held_v9.csv $SP/held_v9.csv
echo "train: $(($(wc -l < $A/auto_all23_train.csv) - 1)) points; held_v9: $(($(wc -l < $A/held_v9.csv) - 1)) points"
