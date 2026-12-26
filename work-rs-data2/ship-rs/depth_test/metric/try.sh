# usage: try.sh <name> <RealityScan arguments between loading and the report>   (processor only, card hidden)
cd /c/Projects/Turva-Photogrammetry; n=$1; shift
.venv/Scripts/python.exe work-rs-data2/ship-rs/depth_test/rs_small.py work-rs-data2/ship-rs/depth_test/metric/$n.log --limit ${LIM:-40} -- -loadColmap "C:\Projects\Turva-Photogrammetry\work-rs-data2\ship-rs\\rs1\\input\\images.txt" "$@" -printReport "AFTER $REP" -quit > work-rs-data2/ship-rs/depth_test/metric/$n.exit 2>&1
echo "== $n $(cat work-rs-data2/ship-rs/depth_test/metric/$n.exit)"; grep -v "^Executing\|^Using\|^RealityScan\|^Added\|^Importing\|^Loading" work-rs-data2/ship-rs/depth_test/metric/$n.log | cut -c1-600
