#!/bin/bash
# recess_chain.sh (2026-12-20): once the run28 chain has finished (GPU free): run26 (the one shown in Rhino) and run28 meshed
# with the lifeboat bay, gangway notch, stepped paravane openings and forward walkway cutaways (both sides) and anchor pockets cut. run26 with the click file closest to its 2026-12-19 15:25 mesh; run28 with its
# filtered sight-line clicks (as in run28_chain.sh).
cd /c/Projects/Turva-Photogrammetry
D=work-rs-data2/shipsdf
log() { echo "$(date '+%a %H:%M:%S') $*"; }
until grep -q "run28 chain done\|run28 failed" $D/run28_chain.log 2>/dev/null; do sleep 60; done
log "recess chain start"
bash $D/recess/recess_after.sh run26 $D/recess/recess_v5.npz nobuild --cp-clicks ../Archive/clicks_manual_before_del_auto69_s005_20261219.csv
bash $D/recess/recess_after.sh run28 $D/recess/recess_run28.npz build --cp-clicks work-rs-data2/shipsdf/clicks_sight_20261219.csv
log "recess chain done"
