#!/bin/bash
# after_run10.sh: wait for run10 training to finish, then finalize10.sh and the photo comparison (run9 / run9 filled / run10)
cd /c/Projects/Turva-Photogrammetry
D=work-rs-data2/shipsdf; SP=/c/Projects/Turva-Photogrammetry/scratch
until grep -q "^it  16000 " $D/run10.out; do
  grep -q "Traceback" $D/run10.out && { echo "run10 training failed"; tail -5 $D/run10.out; exit 1; }
  sleep 60
done
for i in $(seq 1 60); do [ $D/run10/model.pt -nt $D/run10/train.log ] && break; sleep 10; done
sleep 45
echo "run10 training done $(date)"
$D/finalize10.sh run10
PYTHONPATH=".;$SP" .venv/Scripts/python.exe -u $SP/photo_vs_meshes.py $D/eval/photos_run9_run9filled_run10.jpg \
  --meshes "run9=$D/run9/sdf_final.obj,run9 filled=$D/run9/sdf_final_vis.obj,run10=$D/run10/sdf_final.obj" \
  --photos user_aftdeck_fwd --target 41,0,14,3 69,0,16,3 --samples 14000000
echo "after_run10 done $(date)"
