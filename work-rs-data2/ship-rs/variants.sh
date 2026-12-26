#!/bin/bash
# variants.sh <name> [<name> ...]   (25 Dec 2026)  the whole ship in RealityScan with the same photos, cameras and points, other settings; then the check
# against the held-back points.  base = the program's own defaults (High)
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; PY=.venv/Scripts/python.exe
declare -A Q=([base]=high [calm]=high [calmer]=high [normal]=normal [contrast]=high [nopoints]=high [margin]=high [contrastcalm]=high)
declare -A I=([base]=rs1 [calm]=rs1 [calmer]=rs1 [normal]=rs1 [contrast]=rs2 [nopoints]=rs0 [margin]=rs1 [contrastcalm]=rs2)
declare -A S=([base]="" [calm]="--set mvsMinSampleDistance=0.02 --set mvsDefaultNoiseFactor=2 --set mvsLowTextureNoiseFactor=5 --set mvsLowTextureGroupingFactor=1" [calmer]="--set mvsMinSampleDistance=0.03 --set mvsDefaultNoiseFactor=4 --set mvsLowTextureNoiseFactor=10 --set mvsLowTextureGroupingFactor=1 --set mvsSmoothingWeight=3" [normal]="--set mvsMinSampleDistance=0.02" [contrast]="" [nopoints]="" [margin]="--set MvsGeometryMarginStyle=true" [contrastcalm]="--set mvsMinSampleDistance=0.02 --set mvsDefaultNoiseFactor=2 --set mvsLowTextureNoiseFactor=5 --set mvsLowTextureGroupingFactor=1")
for v in "$@"; do
  free=$(df --output=avail -BG /c | tail -n 1 | tr -dc 0-9); [ "$free" -lt 12 ] && { echo "only $free GB left on C:, stopped before $v"; break; }
  T=v_$v; echo "$(date '+%H:%M:%S') $v: ${Q[$v]}, input ${I[$v]}, ${S[$v]:-defaults}"
  $PY -u tools_ship_rs.py run --tag $T --input ${I[$v]} --quality ${Q[$v]} ${S[$v]} || { echo "$v FAILED"; continue; }
  $PY -u tools_ship_rs.py take --tag $T > work-rs-data2/ship-rs/$T/take.log 2>&1 &
done
wait; for v in "$@"; do echo "--- $v"; tail -n 3 work-rs-data2/ship-rs/v_$v/take.log; done
echo "$(date '+%H:%M:%S') variants done"
