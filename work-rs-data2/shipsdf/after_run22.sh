#!/bin/bash
# after_run22.sh [base]: wait for run22 (final: run21 settings with every automatic point trained, --extra-holdout 0), then finalize10.sh
# and the checks that stay meaningful when all automatic points are trained: control points, open spaces, deck heights, photo comparison,
# close-ups, flatness, centreline, outline, the 16 v3 test points no run trains on, bumps and spikes at the trained points
cd /c/Projects/Turva-Photogrammetry
BASE=${1:-run21}
D=work-rs-data2/shipsdf; SP=/c/Projects/Turva-Photogrammetry/scratch
A=work-rs-data2/auto_points
until grep -q "^it  16000 " $D/run22.out; do
  grep -q "Traceback" $D/run22.out && { echo "run22 training failed"; tail -5 $D/run22.out; exit 1; }
  sleep 60
done
for i in $(seq 1 60); do [ $D/run22/model.pt -nt $D/run22/train.log ] && break; sleep 10; done
sleep 45
echo "run22 training done $(date)"
$D/finalize10.sh run22
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/cp_compare.py $BASE run22
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/diag_boxes.py $D/$BASE $D/run22
echo "deck heights run22:"; PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_deck_heights.py $D/run22
PYTHONPATH=".;$SP" .venv/Scripts/python.exe -u $SP/photo_vs_meshes.py $D/eval/photos_${BASE}_run22.jpg \
  --meshes "$BASE=$D/$BASE/sdf_final.obj,run22=$D/run22/sdf_final.obj" \
  --photos user_aftdeck_fwd --target 41,0,14,3 69,0,16,3 --samples 14000000
VIEWS="56,-13,33:56,0,22:30 82,-6,27:64,0,19:30 84,-9,24:72,0,16:30 22,-10,25:38,0,15:30 17,-11,20:17,0,8:30 64,-15,24:56,0,20:30 79,-14,18.5:77,-2,16.7:30"
for m in $D/$BASE/sdf_final.obj $D/run22/sdf_final.obj; do
  PYTHONPATH=. .venv/Scripts/python.exe -u $SP/closeup.py $m $SP/close22_$(basename $(dirname $m))_$(basename $m .obj).jpg $VIEWS | tail -1
done
echo "network vs prior at the deck points:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/shadow_check.py $D/run22 26 62 63 64 65 66 75 76 33 34 67 44 45 46 38 39 40 41 36 37
echo "flatness where the user model has flat faces:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/plane_check.py work-rs-data2/usermodel/axes_run15.npz $D/$BASE/sdf_final.obj $D/run22/sdf_final.obj
echo "centreline:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/crease.py $BASE run22
echo "outline on the 20 clean held-out photos, masks shrunk by their measured growth:"
for r in $BASE run22; do
  PYTHONPATH=. .venv/Scripts/python.exe tools_sil_eval.py work-rs-data2/control-mesh-ba12 $D/$r/sdf_final.obj $D/eval/silclean_${r}_erode.csv --zmin 4.7 \
    --names $D/holdout_clean_offboard.txt --erode-file $D/mask_growth_ba12.tsv --erode 3.5 | tail -1 | sed "s/^/$r: /"
done
echo "v3 automatic points that no run trained on (auto_v3_new.csv, 16 points):"
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py $A/auto_v3_new.csv $BASE run22
echo "v9 automatic points kept back from every run (held_v9.csv: v9 points with index % 5 == 0):"
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py $A/held_v9.csv $BASE run22
echo "all automatic points of auto_all22 (run22 trained on all of them):"
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py $A/auto_all22.csv $BASE run22 | grep -v "^   "
echo "trained v9 points (in run22 only):"
awk -F, 'NR==1 {print; next} {split($1, a, " "); if (a[2] + 0 >= 989) print}' $A/auto_all23_train.csv > $SP/train_v9.csv
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py $SP/train_v9.csv $BASE run22 | grep -v "^   "
echo "bumps at the trained automatic points (disc r 0.12 m around them; normal tilt at the point):"
for r in $BASE run22; do PYTHONPATH=. .venv/Scripts/python.exe $SP/patch_test.py $r 0.12; done
echo "spikes and pits at each run's own trained points:"
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/spike_test.py $BASE $A/auto_all22.csv 0.15 | head -n 2
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/spike_test.py run22 $A/auto_all23_train.csv 0.15 --all | head -n 40
echo "field around CPs 79/80 (funnel tops?) and 9/10:"
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/cp_probe.py run22 79,80,9,10
echo "after_run22 done $(date)"
