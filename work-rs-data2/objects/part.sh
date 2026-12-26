#!/bin/bash
# part.sh <object> masks|rs|net|tex   (25 Dec 2026)  one part of the ship as its own photogrammetry run, with the solve's new cameras and the part's
# matched points; no shapes are closed or built by hand (as asked)
set -e
cd /c/Projects/Turva-Photogrammetry
export PYTHONPATH=. TURVA_BA=work-rs-data2/control-mesh-ba13 TURVA_TRUST=work-rs-data2/shipsdf/run32_inputs/photo_trust_ba13.txt TURVA_RUN=work-rs-data2/shipsdf/run32
PY=.venv/Scripts/python.exe; O=$1; D=work-rs-data2/objects/$O; RS=${RS:-rsp1}; NET=${NET:-p1}; RUN=work-rs-data2/shipsdf/${SHIP:-run33}; MESH=${MESH:-sdf_final}
log() { echo "$(date '+%H:%M:%S') $O $*"; }
case $2 in
masks) $PY -u tools_part_masks.py sam $O --dev cuda ;;
rs) $PY -u tools_ship_rs.py part --object $O --tag $RS; $PY -u tools_ship_rs.py run --object $O --tag $RS; $PY -u tools_ship_rs.py take --object $O --tag $RS --min-faces 300 ;;
net)
  A="--run $RUN --mesh $MESH --align $D/align_p.json --masks masks_auto --drop $D/drop_auto.txt"
  $PY tools_shipsdf_object.py train $O --tag $NET $A --points align_p_points.npz,$RS/surface_points.npz --warm 700 --points-start 0 --iters ${ITERS:-3500} --level-every 300 --images 32 --rays 64 --coarse 48 --up 12 --finest 640 --log2T 19 --s-floor 15,90 --w-smooth 0.04 --smooth-r 0.025 --gpu-frac ${GF:-0.45}
  $PY tools_shipsdf_object.py mesh $O --tag $NET --run $RUN --step 0.02 --raw --gpu-frac ${GF:-0.45}
  $PY tools_shipsdf_object.py check $O --tag $NET $A --coarse 48 --up 12 --check-step 3 --gpu-frac ${GF:-0.45} ;;
net2)   # 25 Dec 2026, 11:55: the ship's checked points, smoothed over the flat patch around them and only where the photos see the part, give the rough shape and fade; cells no finer than the photos; patches compared between photos
  A="--run $RUN --mesh $MESH --align $D/align_p.json --masks masks_auto --drop $D/drop_auto.txt"; X=tools_shipsdf_object_next.py
  $PY $X train $O --tag $NET $A --points ties:work-rs-data2/shipsdf/run36_inputs/ties_run36.npz --points-mask --points-sd 0.08 --warm 700 --warm-level 7 --warm-smooth 0.05 --warm-smooth-r 0.06 --points-start 0 --points-fade 0.6,0.3 --iters ${ITERS:-3500} --level-every 350 --images 32 --rays 64 --coarse 48 --up 12 --finest ${FINEST:-320} --log2T 19 --s-floor 15,90 ${SMOOTH:---w-smooth 0.1 --smooth-r 0.04} --w-ncc ${NCC:-0} --gpu-frac ${GF:-0.45}
  $PY $X mesh $O --tag $NET --run $RUN --step 0.02 --raw --gpu-frac ${GF:-0.45}
  $PY $X check $O --tag $NET $A --coarse 48 --up 12 --check-step 3 --gpu-frac ${GF:-0.45} ;;
tex) F=${3:-$NET/object_mesh.obj}; $PY tools_object_solo.py $O $F --run $RUN --ba $TURVA_BA --trust $TURVA_TRUST --align align_p.json --masks masks_auto --layer "ShipSDF::${4:-${O}_$NET}" --name "$O $F" --no-send ;;
esac
log "$2 done"
