#!/bin/bash
# depth_chain.sh   (morning of 25 Dec 2026): when run 33 is finished: does RealityScan's surface follow the matched points when they come as depth pictures?
# the port side amidships (lifeboat bay, paravane slot, notch) without and with them; then the parts chain goes on
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; PY=.venv/Scripts/python.exe; S=work-rs-data2/shipsdf; R=work-rs-data2/ship-rs; L=$R/depth_chain.log; : > $L; B="26 46.6 2.5 9.8 6.9 16.6"
log() { echo "$(date '+%H:%M:%S') $*" | tee -a $L; }
until grep -q "chain c done\|FAILED" $S/chain_c.log; do sleep 3; done
for v in "tA d2 --plain" "tB d2"; do set -- $v; $PY tools_ship_rs_depth.py run --tag $1 --out $2 $3 --box $B >> $L 2>&1; $PY tools_ship_rs.py take --tag $1 >> $L 2>&1; done
$PY analysis/ship_points_check.py "without=$R/tA/ship_rs.obj" "with=$R/tB/ship_rs.obj" --photos 80 --plating "" > $R/depth_check.txt 2>&1; log "test ready"
until [ -f $R/go_on ] || [ $SECONDS -gt 5400 ]; do sleep 2; done; log "parts chain goes on"
exec bash $S/chain_d.sh
