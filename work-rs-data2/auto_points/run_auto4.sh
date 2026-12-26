#!/bin/bash
# automatic control points v4: every region again, seeded from run 16 (closest surface so far), 8 seed photos per region,
# two searches side by side (GPU cap 0.1 each; no training running)
cd /c/Projects/Turva-Photogrammetry
A=work-rs-data2/auto_points
O="--seeds 8 --corners 200 --max-rms 1.5"
(PYTHONPATH=. .venv/Scripts/python.exe -u tools_auto_points.py run16 $A/auto_v4a.csv $O --sheet $A/auto_v4a_check.jpg \
  --region wheelhouse:56,70,-10,10,18.5,23.5 --region bridge_wings:58,70,-10,10,18.5,22.5 --region compass_top:55,70,-7.5,7.5,22.3,26 \
  --region bridge_deck:42,58,-8.5,8.5,18.3,22.5 --region rear_faces:26,47,-9.5,9.5,9,22 --region rear_decks:26,47,-9,9,10,18.5 \
  --region rear_aftwall:22,30,-9.5,9.5,7.9,17.5 --region aft_stbd:24,44,-10,-7,8,19 --region aft_port:24,44,7,10,8,19 \
  --region heli_gap:66,76,-9,9,13,19.5 --region aft_deck:2,26,-8,8,7.4,9.5 > $A/auto_v4a.log 2>&1; echo "v4a exit $? $(date)") &
(PYTHONPATH=. .venv/Scripts/python.exe -u tools_auto_points.py run16 $A/auto_v4b.csv $O --sheet $A/auto_v4b_check.jpg \
  --region port_side:44,68,7.5,10,10,19.5 --region stbd_side:44,68,-10,-7.5,10,19.5 \
  --region hull_stbd_aft:8,40,-10.6,-5.5,4.8,13.5 --region hull_stbd_mid:40,72,-10.6,-5.5,4.8,13.5 --region hull_stbd_fwd:72,96,-10.6,-4,4.8,15 \
  --region hull_port_aft:8,40,5.5,10.6,4.8,13.5 --region hull_port_mid:40,72,5.5,10.6,4.8,13.5 --region hull_port_fwd:72,96,4,10.6,4.8,15 \
  --region bow:92,100.5,-6,6,4.8,17.5 --region stern:0,8,-10.5,10.5,4.8,11 --region fc_sides:68,92,-9.5,9.5,13,17.6 > $A/auto_v4b.log 2>&1; echo "v4b exit $? $(date)") &
wait
echo "auto4 done $(date)"
