#!/bin/bash
# check_test.sh <test name>  (25 Dec 2026)  pictures straight from the network (card, 1-2 min) and the line-of-sight checks (processor, next to the following job)
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; S=work-rs-data2/shipsdf; T=$1; PY=.venv/Scripts/python.exe; D=${2:-dense}
$PY analysis/ship_views.py $S/eval/net_${T}_a.jpg "run 35=$S/run35" "$T=$S/test_$T" "RealityScan=work-rs-data2/ship-rs/v_base/ship_rs_nolid.obj" --areas lifeboat_bay,walk_stbd,walk_port,stbd_slot,port_slot --n 1 --w 560 --dev cuda --gpu-frac .4 2>&1 | tail -n 1
$PY analysis/ship_views.py $S/eval/net_${T}_b.jpg "run 35=$S/run35" "$T=$S/test_$T" "RealityScan=work-rs-data2/ship-rs/v_base/ship_rs_nolid.obj" --areas stern,aft_deck,stbd_boatbay,notch,compass --n 1 --w 560 --least 12 --dev cuda --gpu-frac .4 2>&1 | tail -n 1
$PY analysis/ship_views.py $S/eval/net_${T}_c.jpg "run 35=$S/run35" "$T=$S/test_$T" "RealityScan=work-rs-data2/ship-rs/v_base/ship_rs_nolid.obj" --areas anchor_port,anchor_stbd,port_panel,mid_deck,forecastle --n 1 --w 560 --least 12 --dev cuda --gpu-frac .4 2>&1 | tail -n 1
(export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3; $PY analysis/ship_ray_check.py run35=$S/run35 $T=$S/test_$T > $S/test_$T.check.txt 2>&1; $PY analysis/ship_ray_check.py run35=$S/run35 $T=$S/test_$T --points work-rs-data2/ship-points/$D --least 6 --n 9000 > $S/test_$T.check_dense.txt 2>&1; echo done >> $S/test_$T.check_dense.txt) &
sleep 1
