#!/bin/bash
# check_run.sh <run> [<model file>]  (25 Dec 2026)  pictures straight from the network next to run 35 and RealityScan (card, 2-3 min)
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; S=work-rs-data2/shipsdf; T=$1; M=${2:-model.pt}; PY=.venv/Scripts/python.exe; G=${GF:-.4}; DV=${DEV:-cuda}
v() { $PY analysis/ship_views.py $S/eval/net_${T}_$1.jpg "run 35=$S/run35" "$T=$S/$T:$M" "RealityScan=work-rs-data2/ship-rs/v_base/ship_rs_nolid.obj" --areas $2 --n ${3:-1} --w 560 --least 12 --dev $DV --gpu-frac $G 2>&1 | tail -n 1; }
v a lifeboat_bay,walk_stbd,walk_port,stbd_slot,port_slot; v b stern,aft_deck,stbd_boatbay,notch,compass; v c anchor_port,anchor_stbd,port_panel,mid_deck,forecastle
