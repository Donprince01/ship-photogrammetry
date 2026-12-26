#!/bin/bash
# tex_rs.sh <tag> <layer> [mesh]   photo texture on a whole-ship RealityScan mesh, Rhino files not sent; prefix in ship-rs/<tag>/last_texture.txt
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; PY=.venv/Scripts/python.exe; T=$1; L=$2; M=${3:-ship_rs}; S=work-rs-data2/shipsdf; I=$S/run32_inputs; BA=work-rs-data2/control-mesh-ba13; D=$S/run32; P=${T//\//_}_tex_$(date +%Y%m%d_%H%M)
$PY -u tools_ship_rs.py dress --tag $T --mesh $M || exit 1
$PY tools_shipsdf_texture.py $BA $D --mesh-file work-rs-data2/ship-rs/$T/$M.obj --page-h 9600 --trust $I/photo_trust_ba13.txt --cp-override $I/cp_overrides_ba13.csv --cam-override $I/cam_overrides_ba13.json --clicks $I/clicks_sight_ba13.csv --tf $BA/rhino/ba12_to_rhino.json --tex-exclude $S/tex_exclude_20261225.json --through $S/run36_inputs/through.npz --wpow 4 --even-sides --gpu-frac 0.45 --prefix $P || exit 1
$PY tools_shipsdf_tex_rhino.py $D $P --layer "$L" --name "RealityScan, 498 photos, fixed new cameras, extra points, nothing cut or added ($P)" --no-send && echo "$P" > work-rs-data2/ship-rs/$T/last_texture.txt
