#!/bin/bash
# one round: carry the corrected cameras to further photos (one process per long shot), then match and solve all photos together
# usage: grow.sh <align in> <align out> [max expected error m, default 0.12]
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; PY=.venv/Scripts/python.exe; D=work-rs-data2/objects/dreggen; IN=$1; OUT=$2; SD=${3:-0.12}
mkdir -p $D/grow; rm -f $D/grow/part_*.json
for s in C-kt0kA8Kuw_s000 2wvUV9YMxco_s001 2wvUV9YMxco_s005 kzPVXWsR3RA_s000 7Zu2H4cpkBQ_s000 rest; do
  $PY -u tools_object_track.py dreggen --align $IN.json --tracks ${IN}_tracks.npz --max-sd $SD --min-inliers 20 --cross --scenes $s --out grow/part_$s.json > $D/grow/log_$s.txt 2>&1 &
done; wait
$PY - $D $IN $OUT <<'P'
import glob, json, sys
d, a, b = sys.argv[1:]; al = json.load(open(f"{d}/{a}.json")); n0 = len(al["cams"]); add = {}
for f in sorted(glob.glob(f"{d}/grow/part_*.json")):
    c = json.load(open(f))["cams"]; new = {k: v for k, v in c.items() if k not in al["cams"]}; add.update(new); print(f"  {f[f.rfind('part_') + 5:-5]:18s} +{len(new)}")
al["cams"].update(add); json.dump(al, open(f"{d}/{b}_start.json", "w"), indent=0); print(f"  {n0} -> {len(al['cams'])} photos")
P
$PY tools_object_tracks.py match dreggen --align ${OUT}_start.json 2>&1 | grep -v "usable\|corrected at"
$PY tools_object_tracks.py solve dreggen --align ${OUT}_start.json --out $OUT --no-clicks --test 0 --iters 10 2>&1 | grep -v "usable\|corrected at" | cut -c1-230
