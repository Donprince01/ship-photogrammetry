#!/bin/bash
# paint only the ship again (the crane keeps its texture): bash retex_ship.sh <tag> [masks]
set -e
cd /c/Projects/Turva-Photogrammetry
export PYTHONPATH=.
PY=.venv/Scripts/python.exe; RUN=work-rs-data2/shipsdf/run31; S=work-rs-data2/shipsdf; TAG=$1; MK=${2:-masks_parts4}; MESH=sdf_recess7_dg$TAG; P=run31_dreggen${TAG}_tex_$(date +%Y%m%d_%H%M)
N=$($PY -c "import json; print(json.load(open('$RUN/${MESH}_parts.json', encoding='utf-8'))['parts'][-1]['faces'])" | tr -d '\r')
$PY tools_shipsdf_texture.py work-rs-data2/control-mesh-ba12 $RUN --mesh $MESH --faces=:-$N --not-objects dreggen --object-masks $MK --page-h 9600 --trust $S/photo_trust_ba12_v4.txt --prefix ${P}_ship --align $S/click_align_run31.json --tex-exclude $S/tex_exclude_pins_20261220.json --wpow 4 --gpu-frac ${GF:-0.45}
$PY tools_shipsdf_tex_rhino.py $RUN ${P}_ship --layer "ShipSDF::run31_dreggen${TAG}_photo_texture" --name "run31 ship, DREGGEN from its own run ($TAG), photo texture" --no-send
echo "$(date +%T) done $P"
