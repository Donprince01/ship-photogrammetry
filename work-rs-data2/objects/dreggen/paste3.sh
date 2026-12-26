#!/bin/bash
# paste an object run of the DREGGEN into run31 in place of the parametric dreggen_crane; the crane gets its texture through the
# cameras corrected at the crane (align4.json), the ship through run31's cameras without the crane's own pixels
# usage: bash work-rs-data2/objects/dreggen/paste3.sh <tag> [cluster m, default 0.02] [align file, default align4.json] [masks, default masks_parts4]
set -e
cd /c/Projects/Turva-Photogrammetry
export PYTHONPATH=.
PY=.venv/Scripts/python.exe
D=work-rs-data2/objects/dreggen; RUN=work-rs-data2/shipsdf/run31; S=work-rs-data2/shipsdf
TAG=$1; CL=${2:-0.02}; AL=${3:-align4.json}; MK=${4:-masks_parts4}; ST=$(date +%Y%m%d_%H%M); MESH=sdf_recess7_dg$TAG; P=run31_dreggen${TAG}_tex_$ST
echo "$(date +%T) paste dreggen:$TAG"
$PY tools_object_paste.py add dreggen:$TAG --run run31 --mesh sdf_recess7_obj --out $MESH --drop-parts dreggen_crane --cluster $CL
N=$($PY -c "import json; print(json.load(open('$RUN/${MESH}_parts.json', encoding='utf-8'))['parts'][-1]['faces'])" | tr -d '\r')
echo "$(date +%T) crane = last $N faces; texture $P (crane, then ship)"
$PY tools_shipsdf_texture.py work-rs-data2/control-mesh-ba12 $RUN --mesh $MESH --faces=-$N: --object dreggen --object-align $AL --object-masks $MK --texel 0.01 --erode 1 --cell 0.04 --wpow 4 --page 8192 --page-h 4096 --gpu-frac 0.4 --prefix ${P}_crane
$PY tools_shipsdf_texture.py work-rs-data2/control-mesh-ba12 $RUN --mesh $MESH --faces=:-$N --not-objects dreggen --object-masks $MK --page-h 9600 --trust $S/photo_trust_ba12_v4.txt --prefix ${P}_ship --align $S/click_align_run31.json --tex-exclude $S/tex_exclude_pins_20261220.json --wpow 4 --gpu-frac ${GF:-0.45}
echo "$(date +%T) rhino files"
for K in crane ship; do $PY tools_shipsdf_tex_rhino.py $RUN ${P}_$K --layer "ShipSDF::run31_dreggen${TAG}_photo_texture" --name "run31 $K, DREGGEN from its own run ($TAG), photo texture" --no-send; done
echo "$(date +%T) done $P"
