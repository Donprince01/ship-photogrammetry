#!/bin/bash
# part_here.sh <object> <tag>      one part as its own run on this PC's card, with the settings of server/part.ps1
#   ITERS=3500 FINEST=288 WS=0.12 GF=0.27 LOG2=19 MIRROR=mirror_x.json (photos of the same part on the other side count too)
cd /c/Projects/Turva-Photogrammetry; O=$1; N=$2; D=work-rs-data2/objects/$O; RUN=work-rs-data2/shipsdf/run36; PY=.venv/Scripts/python.exe; X=tools_shipsdf_object_next.py; L=$D/net_$N.log
export PYTHONPATH=. PYTHONUNBUFFERED=1 TURVA_BA=work-rs-data2/control-mesh-ba13 TURVA_TRUST=work-rs-data2/shipsdf/run32_inputs/photo_trust_ba13.txt TURVA_RUN=work-rs-data2/shipsdf/run32 OMP_NUM_THREADS=3; GF=${GF:-0.27}; rm -f $L.done
A="--run $RUN --mesh sdf_open --align $D/align_p.json --masks masks_auto --drop $D/drop_auto.txt ${MIRROR:+--mirror $MIRROR}"
$PY -u $X train $O --tag $N $A --points ties:work-rs-data2/shipsdf/run37_inputs/ties_run37.npz --points-mask --points-sd 0.08 --warm 700 --warm-level 7 --warm-smooth 0.05 --warm-smooth-r 0.06 --points-start 0 --points-fade 0.6,0.3 --iters ${ITERS:-3500} --level-every 350 --images 32 --rays 64 --coarse 48 --up 12 --finest ${FINEST:-288} --log2T ${LOG2:-19} --s-floor 15,90 --smooth-robust 0.1 --w-smooth ${WS:-0.12} --w-ncc 0 --gpu-frac $GF > $L 2>&1; a=$?
$PY -u $X mesh $O --tag $N --run $RUN --step 0.02 --raw --gpu-frac $GF >> $L 2>&1; b=$?
$PY -u $X check $O --tag $N $A --coarse 48 --up 12 --check-step 3 --gpu-frac $GF >> $L 2>&1; c=$?
echo "train $a mesh $b check $c $(date '+%H:%M:%S')" | tee $L.done
