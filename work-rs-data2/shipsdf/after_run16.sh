#!/bin/bash
# after_run16.sh [base]: wait for run16 training (base run + automatic control points from tools_auto_points.py), then finalize10.sh and the same checks as after_run15 against the base run, plus the automatic points (held out and all)
# control points / open spaces vs $BASE, deck heights, network vs prior at the deck points, deck maps,
# offsets vs the user's Rhino model, photo comparison and close-ups of the problem areas ($BASE, run16)
cd /c/Projects/Turva-Photogrammetry
BASE=${1:-run15}
D=work-rs-data2/shipsdf; SP=/c/Projects/Turva-Photogrammetry/scratch
until grep -q "^it  16000 " $D/run16.out; do
  grep -q "Traceback" $D/run16.out && { echo "run16 training failed"; tail -5 $D/run16.out; exit 1; }
  sleep 60
done
for i in $(seq 1 60); do [ $D/run16/model.pt -nt $D/run16/train.log ] && break; sleep 10; done
sleep 45
echo "run16 training done $(date)"
$D/finalize10.sh run16
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/cp_compare.py $BASE run16
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/diag_boxes.py $D/$BASE $D/run16
PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_offsets.py $D/run16 work-rs-data2/usermodel/offsets_run16 | head -3
echo "deck heights run16:"; PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_deck_heights.py $D/run16
PYTHONPATH=".;$SP" .venv/Scripts/python.exe -u $SP/photo_vs_meshes.py $D/eval/photos_${BASE}_run16.jpg \
  --meshes "$BASE=$D/$BASE/sdf_final.obj,run16=$D/run16/sdf_final.obj" \
  --photos user_aftdeck_fwd --target 41,0,14,3 69,0,16,3 --samples 14000000
# close-ups of the areas the user named: compass deck, bridge deck, helideck-superstructure gap, aft superstructure, aft deck
VIEWS="56,-13,33:56,0,22:30 82,-6,27:64,0,19:30 84,-9,24:72,0,16:30 22,-10,25:38,0,15:30 17,-11,20:17,0,8:30 64,-15,24:56,0,20:30 79,-14,18.5:77,-2,16.7:30"
for m in $D/$BASE/sdf_final.obj $D/run16/sdf_final.obj; do
  PYTHONPATH=. .venv/Scripts/python.exe -u $SP/closeup.py $m $SP/close16_$(basename $(dirname $m))_$(basename $m .obj).jpg $VIEWS | tail -1
done
echo "network vs prior at the deck points:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/shadow_check.py $D/run16 26 62 63 64 65 66 75 76 33 34 67 44 45 46 38 39 40 41 36 37
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/deck_maps_run.py run16
echo "flatness where the user model has flat faces:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/plane_check.py work-rs-data2/usermodel/axes_run15.npz $D/$BASE/sdf_final.obj $D/run16/sdf_final.obj
echo "centreline:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/crease.py $BASE run16
echo "automatic control points (held out of training, index % 5 == 0):"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py work-rs-data2/auto_points/auto_all.csv run14 $BASE run16 --holdout 5
echo "automatic control points (all):"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py work-rs-data2/auto_points/auto_all.csv run14 $BASE run16
echo "after_run16 done $(date)"
