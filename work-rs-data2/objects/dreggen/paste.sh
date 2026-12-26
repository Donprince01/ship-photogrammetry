#!/bin/bash
# paste an object run of the DREGGEN into run31 in place of the parametric dreggen_crane, then photo texture + Rhino files
# usage: bash work-rs-data2/objects/dreggen/paste.sh <tag>      (e.g. v1)
set -e
cd /c/Projects/Turva-Photogrammetry
export PYTHONPATH=.
PY=.venv/Scripts/python.exe
TAG=$1
P=run31_dreggen${TAG}_tex_$(date +%Y%m%d_%H%M)
echo "$(date +%T) paste dreggen:$TAG"
$PY tools_object_paste.py add dreggen:$TAG --run run31 --mesh sdf_recess7_obj --out sdf_recess7_dg$TAG --drop-parts dreggen_crane --cluster 0.02 --strip-near 0.10
echo "$(date +%T) texture $P"
$PY tools_shipsdf_texture.py work-rs-data2/control-mesh-ba12 work-rs-data2/shipsdf/run31 --mesh sdf_recess7_dg$TAG --page-h 9600 --trust work-rs-data2/shipsdf/photo_trust_ba12_v4.txt --prefix $P --align work-rs-data2/shipsdf/click_align_run31.json --tex-exclude work-rs-data2/shipsdf/tex_exclude_pins_20261220.json --wpow 4
echo "$(date +%T) rhino files"
$PY tools_shipsdf_tex_rhino.py work-rs-data2/shipsdf/run31 $P --layer "ShipSDF::run31_dreggen${TAG}_photo_texture" --name "run31 with the DREGGEN from its own object run ($TAG) photo texture" --no-send
echo "$(date +%T) done $P"
