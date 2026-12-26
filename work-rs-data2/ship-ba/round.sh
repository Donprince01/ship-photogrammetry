#!/bin/bash
# one more round of the ship-wide camera solve: match again from the last solve's cameras, solve with 15 % of the details held back
# (EXTRA=<..._recovered.npz>: photos placed by tools_ship_ba_recover.py join in)
# usage: bash work-rs-data2/ship-ba/round.sh <last folder> <last solve name> <new folder> <new solve name> [search width m, default 0.45] [extra solve options]
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; PY=.venv/Scripts/python.exe; O=work-rs-data2/ship-ba
A=$O/$1; N=$O/$3; GT=${5:-0.45}; [ "$1" = "." ] && A=$O; mkdir -p $N
$PY tools_ship_ba.py prep --out $N --start $A/$2.npz --reuse $O --gate 1.0 --gate-tight $GT ${EXTRA:+--extra $EXTRA} > $N/$4.log 2>&1 || exit 1
rm -rf $N/feat; mkdir -p $N/feat
$PY tools_ship_ba.py feat --out $N --workers 6 >> $N/$4.log 2>&1 || exit 1
$PY tools_ship_ba.py match --out $N --workers 6 >> $N/$4.log 2>&1 || exit 1
$PY tools_ship_ba.py solve --out $N --name $4 --test 0.15 "${@:6}" >> $N/$4.log 2>&1 || exit 1
