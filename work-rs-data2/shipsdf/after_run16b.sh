#!/bin/bash
# after_run16b.sh: extra checks once after_run16.sh is done: outline against the shrunk masks (fair for runs trained on
# grown or shrunk masks), the field around the bridge CPs (dents?), and the v3 automatic points that no run trained on
cd /c/Projects/Turva-Photogrammetry
D=work-rs-data2/shipsdf; SP=/c/Projects/Turva-Photogrammetry/scratch
A=work-rs-data2/auto_points
until grep -q "^after_run16 done" $D/after_run16.out 2>/dev/null; do sleep 60; done
echo "outline on the 20 clean held-out photos, masks shrunk by their measured growth:"
for r in run14 run15 run16; do
  PYTHONPATH=. .venv/Scripts/python.exe tools_sil_eval.py work-rs-data2/control-mesh-ba12 $D/$r/sdf_final.obj $D/eval/silclean_${r}_erode.csv --zmin 4.7 \
    --names $D/holdout_clean_offboard.txt --erode-file $D/mask_growth_ba12.tsv --erode 3.5 | tail -1 | sed "s/^/$r: /"
done
echo "field around the bridge CPs (run16):"; PYTHONPATH=. .venv/Scripts/python.exe $SP/cp_probe.py run16 15,16,9,19
echo "v3 automatic points more than 10 cm from every trained point (auto_v3_new.csv, 16 points, no run trained on them):"
PYTHONPATH=. .venv/Scripts/python.exe -u $SP/auto_eval.py $A/auto_v3_new.csv run14 run15 run16
echo "after_run16b done $(date)"
