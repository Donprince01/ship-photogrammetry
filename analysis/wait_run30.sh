#!/bin/bash
# waits for the run30 chain (night_run30.sh, Windows PID 22140) to finish or disappear
cd /c/Projects/Turva-Photogrammetry/work-rs-data2/shipsdf
while true; do
  grep -q "run30 done\|run30 failed\|run30 skipped" night_run30.log && break
  powershell.exe -NoProfile -Command "if (Get-Process -Id 22140 -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }" >/dev/null 2>&1 || { echo "chain process 22140 gone"; break; }
  sleep 120
done
tail -8 night_run30.log; grep "^it" run30.out | tail -1 | cut -c1-160
