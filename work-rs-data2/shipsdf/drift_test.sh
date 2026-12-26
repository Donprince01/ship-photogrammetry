#!/bin/bash
# short tests of what makes the surface sink: drift_test.sh <name> [option=value ...]   (run36's settings with fewer rays, 400 steps of the full schedule)
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=.; S=work-rs-data2/shipsdf; n=$1; shift
c="$(sed "s#shipsdf/run36 #shipsdf/test_$n #; s/--rays 18/--rays 14/; s/--zone-rays 640/--zone-rays 384/; s/--through-rays 192/--through-rays 128/; s/--gpu-frac 0.76/--gpu-frac ${GF:-0.5}/" $S/run36.cmd) --stop-at ${STOP:-33400}"
for a in "$@"; do k=${a%%=*}; v=${a#*=}; if echo "$c" | grep -q -- "$k "; then c=$(echo "$c" | sed "s#$k [^ ]*#$k $v#"); else c="$c $k $v"; fi; done
echo "$c" > $S/test_$n.cmd; .venv/Scripts/python.exe -u $c > $S/test_$n.out 2>&1; grep "^it " $S/test_$n.out | grep -o "it  *[0-9]* \|depth [^ ]* cm, off [0-9.]*\|through [0-9.]*\|smooth [0-9.]*" | tr '\n' ' ' | sed 's/it /\nit /g'; echo; grep "run into something" $S/test_$n.out | cut -c1-150; grep -i "error\|out of memory" $S/test_$n.out | tail -n 2 | cut -c1-200
