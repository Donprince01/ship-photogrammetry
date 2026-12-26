#!/bin/bash
# after_run12.sh: wait for run12 training, then finalize10.sh, control points / open spaces vs run11, deck heights,
# offsets vs the user's Rhino model, photo comparison and close-ups of the problem areas (run11, run11 + prior, run12)
cd /c/Projects/Turva-Photogrammetry
D=work-rs-data2/shipsdf; SP=/c/Projects/Turva-Photogrammetry/scratch
until grep -q "^it  16000 " $D/run12.out; do
  grep -q "Traceback" $D/run12.out && { echo "run12 training failed"; tail -5 $D/run12.out; exit 1; }
  sleep 60
done
for i in $(seq 1 60); do [ $D/run12/model.pt -nt $D/run12/train.log ] && break; sleep 10; done
sleep 45
echo "run12 training done $(date)"
$D/finalize10.sh run12
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/cp_compare.py run11 run12
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/diag_boxes.py $D/run11 $D/run12
PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_offsets.py $D/run12 work-rs-data2/usermodel/offsets_run12 | head -3
echo "deck heights run12:"; PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_deck_heights.py $D/run12
PYTHONPATH=".;$SP" .venv/Scripts/python.exe -u $SP/photo_vs_meshes.py $D/eval/photos_run11_run12.jpg \
  --meshes "run11=$D/run11/sdf_final.obj,run12=$D/run12/sdf_final.obj" \
  --photos user_aftdeck_fwd --target 41,0,14,3 69,0,16,3 --samples 14000000
# close-ups of the areas the user named: compass deck, bridge deck, helideck-superstructure gap, aft superstructure, aft deck
VIEWS="56,-13,33:56,0,22:30 82,-6,27:64,0,19:30 84,-9,24:72,0,16:30 22,-10,25:38,0,15:30 17,-11,20:17,0,8:30 64,-15,24:56,0,20:30"
for m in $D/run11/sdf_final.obj $D/run11/sdf_prior.obj $D/run12/sdf_final.obj; do
  PYTHONPATH=. .venv/Scripts/python.exe -u $SP/closeup.py $m $SP/close12_$(basename $(dirname $m))_$(basename $m .obj).jpg $VIEWS | tail -1
done
echo "after_run12 done $(date)"
