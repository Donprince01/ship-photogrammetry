#!/bin/bash
# after_run21.sh [base]: wait for run21 training (best of run19/run20 + the v7/v8 automatic points, auto_all22), then finalize10.sh and the same checks as after_run18 against the base run
# control points / open spaces vs $BASE, deck heights, network vs prior at the deck points, deck maps,
# offsets vs the user's Rhino model, photo comparison and close-ups of the problem areas ($BASE, run21)
cd /c/Projects/Turva-Photogrammetry
BASE=${1:-run19}
D=work-rs-data2/shipsdf; SP=/c/Projects/Turva-Photogrammetry/scratch
until grep -q "^it  16000 " $D/run21.out; do
  grep -q "Traceback" $D/run21.out && { echo "run21 training failed"; tail -5 $D/run21.out; exit 1; }
  sleep 60
done
for i in $(seq 1 60); do [ $D/run21/model.pt -nt $D/run21/train.log ] && break; sleep 10; done
sleep 45
echo "run21 training done $(date)"
$D/finalize10.sh run21
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/cp_compare.py $BASE run21
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/diag_boxes.py $D/$BASE $D/run21
PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_offsets.py $D/run21 work-rs-data2/usermodel/offsets_run21 | head -3
echo "deck heights run21:"; PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_deck_heights.py $D/run21
PYTHONPATH=".;$SP" .venv/Scripts/python.exe -u $SP/photo_vs_meshes.py $D/eval/photos_${BASE}_run21.jpg \
  --meshes "$BASE=$D/$BASE/sdf_final.obj,run21=$D/run21/sdf_final.obj" \
  --photos user_aftdeck_fwd --target 41,0,14,3 69,0,16,3 --samples 14000000
# close-ups of the areas the user named: compass deck, bridge deck, helideck-superstructure gap, aft superstructure, aft deck
VIEWS="56,-13,33:56,0,22:30 82,-6,27:64,0,19:30 84,-9,24:72,0,16:30 22,-10,25:38,0,15:30 17,-11,20:17,0,8:30 64,-15,24:56,0,20:30 79,-14,18.5:77,-2,16.7:30"
for m in $D/$BASE/sdf_final.obj $D/run21/sdf_final.obj; do
  PYTHONPATH=. .venv/Scripts/python.exe -u $SP/closeup.py $m $SP/close21_$(basename $(dirname $m))_$(basename $m .obj).jpg $VIEWS | tail -1
done
echo "network vs prior at the deck points:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/shadow_check.py $D/run21 26 62 63 64 65 66 75 76 33 34 67 44 45 46 38 39 40 41 36 37
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/deck_maps_run.py run21
echo "flatness where the user model has flat faces:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/plane_check.py work-rs-data2/usermodel/axes_run15.npz $D/$BASE/sdf_final.obj $D/run21/sdf_final.obj
echo "centreline:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/crease.py $BASE run21
A=work-rs-data2/auto_points
echo "automatic control points (held out of training, index % 5 == 0, auto_all20):"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py $A/auto_all20.csv $BASE run21 --holdout 5
echo "automatic control points (all of auto_all20, trained ones included):"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py $A/auto_all20.csv $BASE run21

echo "outline on the 20 clean held-out photos, masks shrunk by their measured growth:"
for r in $BASE run21; do
  PYTHONPATH=. .venv/Scripts/python.exe tools_sil_eval.py work-rs-data2/control-mesh-ba12 $D/$r/sdf_final.obj $D/eval/silclean_${r}_erode.csv --zmin 4.7 \
    --names $D/holdout_clean_offboard.txt --erode-file $D/mask_growth_ba12.tsv --erode 3.5 | tail -1 | sed "s/^/$r: /"
done
echo "v3 automatic points that no run trained on (auto_v3_new.csv, 16 points):"
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py $A/auto_v3_new.csv $BASE run21
echo "bumps at the trained automatic points (disc r 0.12 m around them; normal tilt at the point):"
for r in $BASE run21; do PYTHONPATH=. .venv/Scripts/python.exe $SP/patch_test.py $r 0.12; done
echo "field around CPs 3, 7, 9, 15, 16, 19 (run21):"; PYTHONPATH=. .venv/Scripts/python.exe $SP/cp_probe.py run21 3,7,9,15,16,19
echo "held-out automatic points split (base <232, new 232-387, v5 388-587, v6 588+):"
for f in held_base held_new held_v5 held_v6; do echo "  $f:"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py $SP/$f.csv $BASE run21 | grep -v "^   "; done
echo "held-out error against the distance to the nearest trained automatic point (each run against its own trained set):"
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/held_vs_gap.py $A/auto_all20.csv $BASE run21 > $SP/held_gap21.txt 2>&1; head -n 14 $SP/held_gap21.txt
echo "surface around the trained automatic points over 0.4 m (face-gated disc, auto_all20 trained points):"
for r in $BASE run21; do PYTHONPATH=. .venv/Scripts/python.exe -u $SP/patch_gate_test2.py $r 0.4 0.85 $A/auto_all20.csv; done
echo "port/starboard side points (held out, auto_all20):"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/side_bias.py $A/auto_all20.csv $BASE run21
echo "outer ring 0.4-0.8 m around the trained automatic points (cos 0.9, maxoff 0.12):"
for r in $BASE run21; do PYTHONPATH=. .venv/Scripts/python.exe -u $SP/ring_test.py $r 0.4 0.8 0.9 0.12 | head -4; done
echo "held-out automatic points of auto_all22 (index % 5 == 0: old 126 + v7 + v8):"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py $A/auto_all22.csv $BASE run21 --holdout 5 | grep -v "^   "
for f in held_v7 held_v8; do [ -f $SP/$f.csv ] && { echo "  $f (no run before run21 trained on these):"; PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py $SP/$f.csv $BASE run21; }; done
echo "run21 held-out error against the gap to its own trained points (auto_all22):"
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/held_vs_gap.py $A/auto_all22.csv run21 > $SP/held_gap21b.txt 2>&1; head -n 3 $SP/held_gap21b.txt
echo "after_run21 done $(date)"
