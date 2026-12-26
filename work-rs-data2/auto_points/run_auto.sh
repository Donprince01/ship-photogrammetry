#!/bin/bash
# automatic control points: v1 = weak superstructure areas, v2 = hull, bow, stern, forecastle sides (both from run14)
cd /c/Projects/Turva-Photogrammetry
A=work-rs-data2/auto_points
PYTHONPATH=. .venv/Scripts/python.exe -u tools_auto_points.py run14 $A/auto_v1b.csv --seeds 6 --corners 150 --max-rms 1.5 --sheet $A/auto_v1b_check.jpg \
  --region rear_faces:26,47,-9.5,9.5,9,22 \
  --region aft_stbd:24,44,-10,-7,8,19 --region aft_port:24,44,7,10,8,19 --region wheelhouse:56,70,-10,10,18.5,23.5 \
  --region bridge_deck:42,58,-8.5,8.5,18.3,22.5 > $A/auto_v1b.log 2>&1
echo "v1 exit $? $(date)"
PYTHONPATH=. .venv/Scripts/python.exe -u tools_auto_points.py run14 $A/auto_v2.csv --seeds 6 --corners 150 --max-rms 1.5 --sheet $A/auto_v2_check.jpg \
  --region hull_stbd_aft:8,40,-10.6,-5.5,4.8,13.5 --region hull_stbd_mid:40,72,-10.6,-5.5,4.8,13.5 --region hull_stbd_fwd:72,96,-10.6,-4,4.8,15 \
  --region hull_port_aft:8,40,5.5,10.6,4.8,13.5 --region hull_port_mid:40,72,5.5,10.6,4.8,13.5 --region hull_port_fwd:72,96,4,10.6,4.8,15 \
  --region bow:92,100.5,-6,6,4.8,17.5 --region stern:0,8,-10.5,10.5,4.8,11 --region fc_sides:68,92,-9.5,9.5,13,17.6 > $A/auto_v2.log 2>&1
echo "v2 exit $? $(date)"
