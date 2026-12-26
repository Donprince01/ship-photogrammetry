#!/bin/bash
# after_run11.sh: wait for run11 training, then finalize10.sh, control points / open spaces vs run9, offsets vs the user's Rhino model, photo comparison
cd /c/Projects/Turva-Photogrammetry
D=work-rs-data2/shipsdf; SP=/c/Projects/Turva-Photogrammetry/scratch
until grep -q "^it  16000 " $D/run11.out; do
  grep -q "Traceback" $D/run11.out && { echo "run11 training failed"; tail -5 $D/run11.out; exit 1; }
  sleep 60
done
for i in $(seq 1 60); do [ $D/run11/model.pt -nt $D/run11/train.log ] && break; sleep 10; done
sleep 45
echo "run11 training done $(date)"
$D/finalize10.sh run11
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/cp_compare.py run9 run11
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/diag_boxes.py $D/run9 $D/run11
PYTHONPATH=. .venv/Scripts/python.exe -u work-rs-data2/usermodel/um_offsets.py $D/run11 work-rs-data2/usermodel/offsets_run11 | head -3
PYTHONPATH=".;$SP" .venv/Scripts/python.exe -u $SP/photo_vs_meshes.py $D/eval/photos_run9filled_run11.jpg \
  --meshes "run9 filled=$D/run9/sdf_final_vis.obj,run11=$D/run11/sdf_final.obj" \
  --photos user_aftdeck_fwd --target 41,0,14,3 69,0,16,3 --samples 14000000
echo "after_run11 done $(date)"
