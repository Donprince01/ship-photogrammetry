#!/bin/bash
cd /c/Projects/Turva-Photogrammetry; R=run35; [ -f work-rs-data2/shipsdf/run36/sdf_open.obj ] && R=run36; SHIP=$R MESH=sdf_open NET=p2 FINEST=288 ITERS=3000 SMOOTH="--smooth-robust 0.1 --w-smooth 0.05" bash work-rs-data2/objects/part.sh davit_port net2 > work-rs-data2/objects/davit_port/net_p2.log 2>&1; grep "IoU" work-rs-data2/objects/davit_port/net_p2.log | cut -c1-160
