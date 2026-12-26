#!/bin/bash
# final_parts.sh <run> <tag of the result> <object>:<tag> ...      the ship with every part that had its own run: fine mesh with room for them (hull pieces blended in), parts
# joined, photo texture per part and for the ship, Rhino files on one new layer (not sent). This PC's card; about an hour.   STEP=mesh|texture does only that half
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.:analysis PYTHONUNBUFFERED=1; PY=.venv/Scripts/python.exe; S=work-rs-data2/shipsdf; R=$1; T=$2; shift 2; D=$S/$R; L=$S/run37_inputs/final_$R$T.log
log() { echo "$(date '+%H:%M:%S') $*" | tee -a $L; }
if [ "${STEP:-mesh}" = mesh ]; then
  for x in "$@"; do o=${x%:*}; t=${x#*:}; grep -q '"blend"' work-rs-data2/objects/$o/object.json || [ -f work-rs-data2/objects/$o/$t/part.npz ] || { log "$x is not prepared"; exit 1; }; done
  $PY tools_shipsdf_fine.py ship $D --base sdf_open --name sdf_open$T --parts "$(echo "$@" | tr ' ' ',')" --gpu-frac ${GF:-0.5} > $S/${R}_final$T.out 2>&1 || { log "mesh FAILED"; exit 1; }; log "mesh: $(tail -n 1 $S/${R}_final$T.out | cut -c1-160)"
  $PY tools_shipsdf_parts.py join $D "$@" --mesh sdf_open$T --out sdf$T --no-cut >> $S/${R}_final$T.out 2>&1 || { log "join FAILED"; exit 1; }; log "joined: $(tail -n 1 $S/${R}_final$T.out | cut -c1-260)"
fi
[ "${STEP:-texture}" = texture ] && { $PY tools_shipsdf_tex_parts.py $D sdf$T --layer "ShipSDF::${R}${T}_photo_texture" --gpu-frac ${GF:-0.48} --short ${T#_} >> $S/${R}_final$T.out 2>&1; log "textures: $(grep -c ' ok in ' $S/${R}_final$T.out) ok, $(grep -c 'FAILED' $S/${R}_final$T.out) failed"; }
log "final_parts done"
