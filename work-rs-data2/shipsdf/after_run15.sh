#!/bin/bash
# after_run15.sh: wait for run15 training (run14 + smooth mirror + plane directions from the user's model + sight lines in the mesh fill), then finalize10.sh,
# control points / open spaces vs run14, deck heights, network vs prior at the deck points, deck maps,
# offsets vs the user's Rhino model, photo comparison and close-ups of the problem areas (run14, run15)
cd /c/Projects/Turva-Photogrammetry
D=work-rs-data2/shipsdf; SP=/c/Projects/Turva-Photogrammetry/scratch
until grep -q "^it  16000 " $D/run15.out; do
  grep -q "Traceback" $D/run15.out && { echo "run15 training failed"; tail -5 $D/run15.out; exit 1; }
  sleep 60
done
for i in $(seq 1 60); do [ $D/run15/model.pt -nt $D/run15/train.log ] && break; sleep 10; done
sleep 45
echo "run15 training done $(date)"
$D/finalize10.sh run15
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/cp_compare.py run14 run15
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/diag_boxes.py $D/run14 $D/run15
PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_offsets.py $D/run15 work-rs-data2/usermodel/offsets_run15 | head -3
echo "deck heights run15:"; PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_deck_heights.py $D/run15
PYTHONPATH=".;$SP" .venv/Scripts/python.exe -u $SP/photo_vs_meshes.py $D/eval/photos_run14_run15.jpg \
  --meshes "run14=$D/run14/sdf_final.obj,run15=$D/run15/sdf_final.obj" \
  --photos user_aftdeck_fwd --target 41,0,14,3 69,0,16,3 --samples 14000000
# close-ups of the areas the user named: compass deck, bridge deck, helideck-superstructure gap, aft superstructure, aft deck
VIEWS="56,-13,33:56,0,22:30 82,-6,27:64,0,19:30 84,-9,24:72,0,16:30 22,-10,25:38,0,15:30 17,-11,20:17,0,8:30 64,-15,24:56,0,20:30 79,-14,18.5:77,-2,16.7:30"
for m in $D/run14/sdf_final.obj $D/run15/sdf_final.obj; do
  PYTHONPATH=. .venv/Scripts/python.exe -u $SP/closeup.py $m $SP/close15_$(basename $(dirname $m))_$(basename $m .obj).jpg $VIEWS | tail -1
done
echo "network vs prior at the deck points:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/shadow_check.py $D/run15 26 62 63 64 65 66 75 76 33 34 67 44 45 46 38 39 40 41 36 37
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/deck_maps_run.py run15
echo "flatness where the user model has flat faces:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/plane_check.py work-rs-data2/usermodel/axes_run15.npz $D/run14/sdf_final.obj $D/run15/sdf_final.obj
echo "centreline:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/crease.py run14 run15
echo "after_run15 done $(date)"
