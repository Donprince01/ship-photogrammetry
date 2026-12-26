#!/bin/bash
# after_run13.sh: wait for run13 training (run12 + forecastle 0.2 m under the helideck + GPU memory cap), then finalize10.sh,
# control points / open spaces vs run11, deck heights,
# offsets vs the user's Rhino model, photo comparison and close-ups of the problem areas (run11, run11 + prior, run13)
cd /c/Projects/Turva-Photogrammetry
D=work-rs-data2/shipsdf; SP=/c/Projects/Turva-Photogrammetry/scratch
until grep -q "^it  16000 " $D/run13.out; do
  grep -q "Traceback" $D/run13.out && { echo "run13 training failed"; tail -5 $D/run13.out; exit 1; }
  sleep 60
done
for i in $(seq 1 60); do [ $D/run13/model.pt -nt $D/run13/train.log ] && break; sleep 10; done
sleep 45
echo "run13 training done $(date)"
$D/finalize10.sh run13
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/cp_compare.py run11 run13
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/diag_boxes.py $D/run11 $D/run13
PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_offsets.py $D/run13 work-rs-data2/usermodel/offsets_run13 | head -3
echo "deck heights run13:"; PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_deck_heights.py $D/run13
PYTHONPATH=".;$SP" .venv/Scripts/python.exe -u $SP/photo_vs_meshes.py $D/eval/photos_run11_run13.jpg \
  --meshes "run11=$D/run11/sdf_final.obj,run13=$D/run13/sdf_final.obj" \
  --photos user_aftdeck_fwd --target 41,0,14,3 69,0,16,3 --samples 14000000
# close-ups of the areas the user named: compass deck, bridge deck, helideck-superstructure gap, aft superstructure, aft deck
VIEWS="56,-13,33:56,0,22:30 82,-6,27:64,0,19:30 84,-9,24:72,0,16:30 22,-10,25:38,0,15:30 17,-11,20:17,0,8:30 64,-15,24:56,0,20:30 79,-14,18.5:77,-2,16.7:30"
for m in $D/run11/sdf_final.obj $D/run11/sdf_prior.obj $D/run13/sdf_final.obj; do
  PYTHONPATH=. .venv/Scripts/python.exe -u $SP/closeup.py $m $SP/close13_$(basename $(dirname $m))_$(basename $m .obj).jpg $VIEWS | tail -1
done
echo "after_run13 done $(date)"
