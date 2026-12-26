#!/bin/bash
# eval_run26.sh: run26 against run22/run25 on the 83 never-trained points (fixed and original), CPs, hull symmetry.
cd /c/Projects/Turva-Photogrammetry
S=/c/Projects/Turva-Photogrammetry/scratch
A=work-rs-data2/auto_points; PY=.venv/Scripts/python.exe
echo "== 83 test points, symmetry-fixed (mean half-breadth) =="
PYTHONPATH=. $PY $S/paired_test.py run22,run25,run26 $A/held_v9_symfix.csv $A/held_v10_symfix.csv $A/held_v11_symfix.csv $A/held_v12_symfix.csv $A/auto_v3_new_symfix.csv
echo "== 83 test points, original (as triangulated, asymmetric) =="
PYTHONPATH=. $PY $S/paired_test.py run22,run25,run26 $A/held_v9.csv $A/held_v10.csv $A/held_v11.csv $A/held_v12.csv $A/auto_v3_new.csv
echo "== control points run22 vs run26 =="
PYTHONPATH=. $PY -u $S/cp_compare.py run22 run26 | tail -n 25
for r in run22 run26; do
  echo "== hull half-breadth $r =="
  PYTHONPATH=. $PY $S/hull_lines.py work-rs-data2/shipsdf/$r/sdf_final.obj $A/auto_all26_symfix.csv | sed -n '1,2p;14,30p'
done
