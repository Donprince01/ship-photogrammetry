#!/bin/bash
# chain_f.sh   (morning of 25 Dec 2026): after chain e: the six parts as their own runs, two at a time, no shapes closed by hand; the checks of the ship's run;
# the photo texture of the RealityScan ship named in ship-rs/best.txt; the parts' textures. Between the steps: hooks/f_*.sh, each once, for jobs that need the card
cd /c/Projects/Turva-Photogrammetry; S=work-rs-data2/shipsdf; R=work-rs-data2/ship-rs; L=$S/chain_f.log; : > $L; export GF=0.3
log() { echo "$(date '+%H:%M:%S') $*" | tee -a $L; }
hook() { for h in $S/hooks/f_*.sh; do [ -f "$h" ] || continue; mv "$h" "$h.running"; log "hook ${h##*/}"; bash "$h.running" > "${h%.sh}.log" 2>&1 || log "hook ended with an error"; mv "$h.running" "$h.done"; done; }

export SHIP=${SHIP:-run34}
hook
[ -f $S/best_ship.txt ] && export SHIP=$(cat $S/best_ship.txt); log "rest of the ship: $SHIP"
for pair in "lifeboat fc_crane" "port_crane davit_stbd" "blue_boat davit_port"; do
  for o in $pair; do (ITERS=3000 bash work-rs-data2/objects/part.sh $o net > work-rs-data2/objects/$o/net_p1.log 2>&1; log "$o: $(tail -n 2 work-rs-data2/objects/$o/net_p1.log | tr '\n' ' ' | cut -c1-300)") & done; wait
  hook
done
log "parts trained"
RUN=$SHIP bash $S/run32_after.sh checks > $S/${SHIP}_checks.out 2>&1; log "checks done"
hook
T=$(cat $R/best.txt 2>/dev/null || echo v_base); bash $S/tex_rs.sh $T ShipSDF::realityscan_points_photo_texture ship_rs_nolid > $R/$T/texture2.log 2>&1; log "RealityScan texture ($T): $(cat $R/$T/last_texture.txt)"
hook
for o in lifeboat fc_crane port_crane davit_stbd blue_boat davit_port; do bash work-rs-data2/objects/part.sh $o tex > work-rs-data2/objects/$o/tex_p1.log 2>&1; log "$o texture: $(tail -n 2 work-rs-data2/objects/$o/tex_p1.log | tr '\n' ' ' | cut -c1-260)"; done
hook
log "chain f done"
