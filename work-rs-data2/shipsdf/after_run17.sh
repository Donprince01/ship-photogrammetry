#!/bin/bash
# after_run17.sh [base]: wait for run17 training (base run + automatic control points from tools_auto_points.py), then finalize10.sh and the same checks as after_run15 against the base run, plus the automatic points (held out and all)
# control points / open spaces vs $BASE, deck heights, network vs prior at the deck points, deck maps,
# offsets vs the user's Rhino model, photo comparison and close-ups of the problem areas ($BASE, run17)
cd /c/Projects/Turva-Photogrammetry
BASE=${1:-run16}
D=work-rs-data2/shipsdf; SP=/c/Projects/Turva-Photogrammetry/scratch
until grep -q "^it  16000 " $D/run17.out; do
  grep -q "Traceback" $D/run17.out && { echo "run17 training failed"; tail -5 $D/run17.out; exit 1; }
  sleep 60
done
for i in $(seq 1 60); do [ $D/run17/model.pt -nt $D/run17/train.log ] && break; sleep 10; done
sleep 45
echo "run17 training done $(date)"
$D/finalize10.sh run17
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/cp_compare.py $BASE run17
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/diag_boxes.py $D/$BASE $D/run17
PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_offsets.py $D/run17 work-rs-data2/usermodel/offsets_run17 | head -3
echo "deck heights run17:"; PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_deck_heights.py $D/run17
PYTHONPATH=".;$SP" .venv/Scripts/python.exe -u $SP/photo_vs_meshes.py $D/eval/photos_${BASE}_run17.jpg \
  --meshes "$BASE=$D/$BASE/sdf_final.obj,run17=$D/run17/sdf_final.obj" \
  --photos user_aftdeck_fwd --target 41,0,14,3 69,0,16,3 --samples 14000000
# close-ups of the areas the user named: compass deck, bridge deck, helideck-superstructure gap, aft superstructure, aft deck
VIEWS="56,-13,33:56,0,22:30 82,-6,27:64,0,19:30 84,-9,24:72,0,16:30 22,-10,25:38,0,15:30 17,-11,20:17,0,8:30 64,-15,24:56,0,20:30 79,-14,18.5:77,-2,16.7:30"
for m in $D/$BASE/sdf_final.obj $D/run17/sdf_final.obj; do
  PYTHONPATH=. .venv/Scripts/python.exe -u $SP/closeup.py $m $SP/close17_$(basename $(dirname $m))_$(basename $m .obj).jpg $VIEWS | tail -1
done
echo "network vs prior at the deck points:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/shadow_check.py $D/run17 26 62 63 64 65 66 75 76 33 34 67 44 45 46 38 39 40 41 36 37
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/deck_maps_run.py run17
echo "flatness where the user model has flat faces:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/plane_check.py work-rs-data2/usermodel/axes_run15.npz $D/$BASE/sdf_final.obj $D/run17/sdf_final.obj
echo "centreline:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/crease.py $BASE run17
echo "automatic control points (held out of training, index % 5 == 0):"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py work-rs-data2/auto_points/auto_all17.csv run14 $BASE run17 --holdout 5
echo "automatic control points (all):"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py work-rs-data2/auto_points/auto_all17.csv run14 $BASE run17

echo "outline on the 20 clean held-out photos, masks shrunk by their measured growth:"
for r in $BASE run17; do
  PYTHONPATH=. .venv/Scripts/python.exe tools_sil_eval.py work-rs-data2/control-mesh-ba12 $D/$r/sdf_final.obj $D/eval/silclean_${r}_erode.csv --zmin 4.7 \
    --names $D/holdout_clean_offboard.txt --erode-file $D/mask_growth_ba12.tsv --erode 3.5 | tail -1 | sed "s/^/$r: /"
done
echo "v3 automatic points that no run trained on (auto_v3_new.csv, 16 points):"
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py work-rs-data2/auto_points/auto_v3_new.csv run14 $BASE run17
echo "bumps at the trained automatic points (disc r 0.12 m around them; normal tilt at the point):"
for r in $BASE run17; do PYTHONPATH=. .venv/Scripts/python.exe $SP/patch_test.py $r 0.12; done
echo "field around CPs 3, 7, 9, 15, 16, 19 (run17):"; PYTHONPATH=. .venv/Scripts/python.exe $SP/cp_probe.py run17 3,7,9,15,16,19
echo "after_run17 done $(date)"
