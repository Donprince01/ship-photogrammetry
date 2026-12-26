#!/bin/bash
# chain_g.sh (25 Dec, 09:55): run 35 with its recesses exactly as trained (sdf_open: air that no photo sees is not filled inside the recesses), the same as a finer mesh, checks, texture; then chain f (parts, RealityScan texture)
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; PY=.venv/Scripts/python.exe; S=work-rs-data2/shipsdf; RS=work-rs-data2/ship-rs; L=$S/chain_g.log; : > $L; log() { echo "$(date '+%H:%M:%S') $*" | tee -a $L; }
log "fine mesh with open recesses"
$PY -u tools_shipsdf_fine.py ship $S/run35 --base sdf_open --name sdf_open_fine --gpu-frac 0.5 > $S/run35_open_fine.out 2>&1 || { log "fine mesh FAILED"; tail -n 3 $S/run35_open_fine.out | cut -c1-300; exit 1; }
log "fine mesh ready: $(tail -n 2 $S/run35_open_fine.out | head -n 1 | cut -c1-150)"
$PY -u analysis/ship_points_check.py "run34=$S/run34/sdf_final.obj" "run35=$S/run35/sdf_final.obj" "35 open=$S/run35/sdf_open.obj" "35 open fine=$S/run35/sdf_open_fine.obj" "RealityScan=$RS/v_base/ship_rs.obj" --photos 120 --csv $S/eval/points_check_g.csv > $S/eval/points_check_g.txt 2>&1; log "points check done"
while [ -f $S/hooks/hold ]; do sleep 3; done
echo run35 > $S/best_ship.txt
RUN=run35 bash $S/run32_after.sh texture sdf_open_fine > $S/run35_tex.out 2>&1; log "texture run 35: $(tail -n 2 $S/run35_tex.out | head -n 1 | cut -c1-200)"
SHIP=run35 exec bash $S/chain_f.sh
