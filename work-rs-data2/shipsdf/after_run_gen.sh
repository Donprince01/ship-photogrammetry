#!/bin/bash
# after_run_gen.sh <run> <run_train.csv> <base> <base_train.csv> [held.csv ...]
# Wait for <run>'s training, finalize10.sh, then the checks of after_run22.sh against <base>. <run_train.csv> / <base_train.csv>
# are the automatic points each run trained on (all rows); every held.csv holds points neither run trained on.
cd /c/Projects/Turva-Photogrammetry
RUN=$1; RTRAIN=$2; BASE=$3; BTRAIN=$4; shift 4
D=work-rs-data2/shipsdf; SP=/c/Projects/Turva-Photogrammetry/scratch
A=work-rs-data2/auto_points
PY=.venv/Scripts/python.exe
until grep -q "^it  16000 " $D/$RUN.out; do
  grep -q "Traceback" $D/$RUN.out && { echo "$RUN training failed"; tail -n 5 $D/$RUN.out; exit 1; }
  sleep 60
done
for i in $(seq 1 60); do [ $D/$RUN/model.pt -nt $D/$RUN/train.log ] && break; sleep 10; done
sleep 45
echo "$RUN training done $(date)"
$D/finalize10.sh $RUN
PYTHONPATH=. $PY -u $SP/cp_compare.py $BASE $RUN
PYTHONPATH=. $PY -u $SP/diag_boxes.py $D/$BASE $D/$RUN
echo "deck heights $RUN:"; PYTHONPATH=. $PY -u work-rs-data2/usermodel/um_deck_heights.py $D/$RUN
PYTHONPATH=".;$SP" $PY -u $SP/photo_vs_meshes.py $D/eval/photos_${BASE}_$RUN.jpg \
  --meshes "$BASE=$D/$BASE/sdf_final.obj,$RUN=$D/$RUN/sdf_final.obj" \
  --photos user_aftdeck_fwd --target 41,0,14,3 69,0,16,3 --samples 14000000
VIEWS="56,-13,33:56,0,22:30 82,-6,27:64,0,19:30 84,-9,24:72,0,16:30 22,-10,25:38,0,15:30 17,-11,20:17,0,8:30 64,-15,24:56,0,20:30 79,-14,18.5:77,-2,16.7:30"
for m in $D/$BASE/sdf_final.obj $D/$RUN/sdf_final.obj; do
  PYTHONPATH=. $PY -u $SP/closeup.py $m $SP/close_${RUN}_$(basename $(dirname $m))_$(basename $m .obj).jpg $VIEWS | tail -n 1
done
echo "network vs prior at the deck points:"; PYTHONPATH=. $PY -u $SP/shadow_check.py $D/$RUN 26 62 63 64 65 66 75 76 33 34 67 44 45 46 38 39 40 41 36 37
echo "flatness where the user model has flat faces:"; PYTHONPATH=. $PY -u $SP/plane_check.py work-rs-data2/usermodel/axes_run15.npz $D/$BASE/sdf_final.obj $D/$RUN/sdf_final.obj
echo "centreline:"; PYTHONPATH=. $PY -u $SP/crease.py $BASE $RUN
echo "outline on the 20 clean held-out photos, masks shrunk by their measured growth:"
for r in $BASE $RUN; do
  PYTHONPATH=. $PY tools_sil_eval.py work-rs-data2/control-mesh-ba12 $D/$r/sdf_final.obj $D/eval/silclean_${r}_erode.csv --zmin 4.7 \
    --names $D/holdout_clean_offboard.txt --erode-file $D/mask_growth_ba12.tsv --erode 3.5 | tail -n 1 | sed "s/^/$r: /"
done
for h in "$@"; do
  echo "held-back automatic points $(basename $h) (neither run trained on them):"
  PYTHONPATH=. $PY -u $SP/auto_eval.py $h $BASE $RUN
done
echo "v3 automatic points that no run trained on (auto_v3_new.csv, 16 points):"
PYTHONPATH=. $PY -u $SP/auto_eval.py $A/auto_v3_new.csv $BASE $RUN
echo "points both runs trained on ($(basename $BTRAIN)):"
PYTHONPATH=. $PY -u $SP/auto_eval.py $BTRAIN $BASE $RUN | grep -v "^   "
echo "points only $RUN trained on:"
awk -F, 'NR == FNR {if (FNR > 1) k[$1] = 1; next} FNR == 1 || !($1 in k)' $BTRAIN $RTRAIN > $SP/train_only_$RUN.csv
PYTHONPATH=. $PY -u $SP/auto_eval.py $SP/train_only_$RUN.csv $BASE $RUN | grep -v "^   "
echo "bumps at the trained automatic points (disc r 0.12 m around them; normal tilt at the point):"
for r in $BASE $RUN; do PYTHONPATH=. $PY $SP/patch_test.py $r 0.12; done
echo "spikes and pits at each run's own trained points:"
PYTHONPATH=. $PY -u $SP/spike_test.py $BASE $BTRAIN 0.15 --all | head -n 2
PYTHONPATH=. $PY -u $SP/spike_test.py $RUN $RTRAIN 0.15 --all | head -n 40
echo "field around CPs 79/80 and 9/10:"
PYTHONPATH=. $PY -u $SP/cp_probe.py $RUN 79,80,9,10
echo "after_$RUN done $(date)"
