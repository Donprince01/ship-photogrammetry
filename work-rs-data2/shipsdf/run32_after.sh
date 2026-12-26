#!/bin/bash
# run32_after.sh mesh|fine|checks|texture   (25 Dec 2026)
# run 32 exactly as it trained: no recess cuts, no hand-made parts (as asked).  mesh -> sdf_final(.obj, _straight.obj); checks -> numbers next to run31 (run31 with its own BA12 cameras,
# run32 with control-mesh-ba13); texture -> photo texture + Rhino files (not sent)
cd /c/Projects/Turva-Photogrammetry
R=${RUN:-run32}; S=work-rs-data2/shipsdf; D=$S/$R; I=$S/run32_inputs; BA=work-rs-data2/control-mesh-ba13; PY=.venv/Scripts/python.exe; E=$S/eval
SP=/c/Projects/Turva-Photogrammetry/scratch
export PYTHONPATH=.
log() { echo "$(date '+%H:%M:%S') $*"; }
for h in $S/hooks/before_$1_*.sh; do                                   # small jobs of their own that need the card right before this step (each runs once)
  [ -f "$h" ] || continue; mv "$h" "$h.running"; log "hook ${h##*/}"; bash "$h.running" > "${h%.sh}.log" 2>&1 || log "hook ended with an error"; mv "$h.running" "$h.done"
done
if [ "$1" = texture ] && [ -f $S/best_ship.txt ]; then R=$(cat $S/best_ship.txt); D=$S/$R; log "texture for $R, the better one of the last runs"; fi
case $1 in
mesh)
  $PY tools_shipsdf.py mesh $BA $D --step 0.12 --name sdf_final --cp-clicks $I/clicks_sight_ba13.csv || exit 1 ;;
fine)                                                                  # the same surface read every 6 cm instead of 12, thinned to 4 million triangles
  $PY -u tools_shipsdf_fine.py ship $D --gpu-frac 0.5 || exit 1 ;;
checks)
  log "held-back automatic points: run31 in its own frame (run31's held list), $R in ba13's"
  $PY -u $SP/auto_eval.py work-rs-data2/auto_points/held_v12_symfix.csv run31 | head -n 2
  $PY -u $SP/auto_eval.py $I/held_all_ba13.csv $R
  log "outline on the held-out photos, masks shrunk by their measured growth"
  $PY tools_sil_eval.py work-rs-data2/control-mesh-ba12 $S/run31/sdf_final.obj $E/silclean_run31_again.csv --zmin 4.7 --names $S/holdout_clean_offboard.txt --erode-file $S/mask_growth_ba12.tsv --erode 3.5 | tail -n 1 | sed 's/^/run31: /'
  $PY tools_sil_eval.py $BA $D/sdf_final.obj $E/silclean_${R}.csv --zmin 4.7 --names $S/holdout_clean_offboard.txt --erode-file $I/mask_growth_ba13.tsv --erode 3.5 | tail -n 1 | sed "s/^/$R: /"
  log "flat where the user's model is flat"
  $PY -u $SP/plane_check.py work-rs-data2/usermodel/axes_run15.npz $S/run31/sdf_final.obj $D/sdf_final.obj ;;
texture)
  P=${R}_tex_$(date +%Y%m%d_%H%M); M=${2:-$([ -f $D/sdf_fine.obj ] && echo sdf_fine || echo sdf_final)}; L=${3:-ShipSDF::${R}_photo_texture}
  $PY tools_shipsdf_texture.py $BA $D --mesh $M --page-h 9600 --trust $I/photo_trust_ba13.txt --cp-override $I/cp_overrides_ba13.csv --cam-override $I/cam_overrides_ba13.json --clicks $I/clicks_sight_ba13.csv --tf $BA/rhino/ba12_to_rhino.json --tex-exclude $S/tex_exclude_20261225.json --through $S/run36_inputs/through.npz --wpow 4 --even-sides --gpu-frac ${GF:-0.45} --prefix $P || exit 1
  $PY tools_shipsdf_tex_rhino.py $D $P --layer "$L" --name "$R as trained (new cameras, no cuts, no added parts), photo texture ($P)" --no-send; echo "$P" > $D/last_texture.txt ;;
esac
log "$1 done"
