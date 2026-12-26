#!/bin/bash
# automatic control points v3 (next to run 16 training, GPU cap 0.1): rear superstructure and aft deck from run15 (flat walls there),
# compass deck, the gap between helideck and superstructure and the bridge wings from run14 (run15's wheelhouse sits 15-35 cm too far out)
cd /c/Projects/Turva-Photogrammetry
A=work-rs-data2/auto_points
PYTHONPATH=. .venv/Scripts/python.exe -u tools_auto_points.py run15 $A/auto_v3a.csv --seeds 6 --corners 150 --max-rms 1.5 --sheet $A/auto_v3a_check.jpg \
  --region rear_aftwall:22,30,-9.5,9.5,7.9,17.5 --region rear_decks:26,47,-9,9,10,18.5 --region aft_deck:2,26,-8,8,7.4,9.5 > $A/auto_v3a.log 2>&1
echo "v3a exit $? $(date)"
PYTHONPATH=. .venv/Scripts/python.exe -u tools_auto_points.py run14 $A/auto_v3b.csv --seeds 6 --corners 150 --max-rms 1.5 --sheet $A/auto_v3b_check.jpg \
  --region compass_top:55,70,-7.5,7.5,22.3,26 --region heli_gap:66,76,-9,9,13,19.5 --region bridge_wings:58,70,-10,10,18.5,22.5 > $A/auto_v3b.log 2>&1
echo "v3b exit $? $(date)"
