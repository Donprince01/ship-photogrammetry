#!/bin/bash
# chain_d.sh   (night of 25 Dec 2026): after chain c: checks of run 33, the RealityScan ship's texture again (without its lid, big triangles filled),
# then the six parts as their own runs, two at a time; no shapes closed by hand
cd /c/Projects/Turva-Photogrammetry; S=work-rs-data2/shipsdf; L=$S/chain_d.log; : > $L; export GF=0.3
log() { echo "$(date '+%H:%M:%S') $*" | tee -a $L; }
until grep -q "chain c done\|FAILED" $S/chain_c.log || [ -f $S/go_d ]; do sleep 5; done
if [ -f $S/run33/sdf_final.obj ]; then export SHIP=run33; else export SHIP=run32; fi; log "rest of the ship: $SHIP"
RUN=$SHIP bash $S/run32_after.sh checks > $S/${SHIP}_checks.out 2>&1; log "checks done"
bash $S/tex_rs.sh v_base ShipSDF::realityscan_points_photo_texture ship_rs_nolid > work-rs-data2/ship-rs/v_base/texture2.log 2>&1; log "RealityScan texture: $(cat work-rs-data2/ship-rs/v_base/last_texture.txt)"
for pair in "lifeboat fc_crane" "port_crane davit_stbd" "blue_boat davit_port"; do
  for o in $pair; do (ITERS=3000 bash work-rs-data2/objects/part.sh $o net > work-rs-data2/objects/$o/net_p1.log 2>&1; log "$o: $(tail -n 2 work-rs-data2/objects/$o/net_p1.log | tr '\n' ' ' | cut -c1-300)") & done; wait
done
log "parts trained"
for o in lifeboat fc_crane port_crane davit_stbd blue_boat davit_port; do bash work-rs-data2/objects/part.sh $o tex > work-rs-data2/objects/$o/tex_p1.log 2>&1; log "$o texture: $(tail -n 2 work-rs-data2/objects/$o/tex_p1.log | tr '\n' ' ' | cut -c1-260)"; done
log "chain d done"
