#!/bin/bash
# dense checked points (tools_ship_dense.py) -> more surface points and more proven open space for run 36
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=. CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3; PY=.venv/Scripts/python.exe; S=work-rs-data2/shipsdf; P=work-rs-data2/ship-points; O=$S/run36_inputs; D=${1:-dense}
$PY - $D <<'PYEOF' || exit 1
import sys, numpy as np
a = np.load("work-rs-data2/shipsdf/run34_inputs/ties_run34.npz"); a = {k: a[k] for k in a.files}; b = np.load(f"work-rs-data2/ship-points/{sys.argv[1]}/points.npz"); X, e, n, k = b["X"].astype(np.float32), b["eff"].astype(np.float32), b["n"].astype(np.float32), b["n_ph"].astype(np.float64)
r = np.random.default_rng(0); near = np.zeros(len(X), bool)
a.update(X=np.concatenate([a["X"], X]), eff=np.concatenate([a["eff"], e]), n=np.concatenate([a["n"], np.zeros_like(n)]), k=np.concatenate([a["k"], k])); np.savez("work-rs-data2/shipsdf/run36_inputs/ties_run36.npz", **a); print(f"surface points: {len(a['X'])}, {len(X)} of them new")
PYEOF
$PY tools_ship_air.py --points $P/p7 --points $P/$D --skip-every 10 --prior $S/run34_inputs/prior_run34b.npz --out $O/prior_run36b.npz --photos 4 --lines 8 --different 4 --share .2 --stray 1 --ties work-rs-data2/shipsdf/run32_inputs/ties_ba13.npz,work-rs-data2/shipsdf/run33_inputs/ties_p3.npz,$S/run34_inputs/ties_p6x.npz --through $O/through.npz --through-photos 2 --through-every 8 --workers 3
$PY tools_ship_sight.py $O/sight_run36.npz $P/p7,.3,4,2,10 $P/$D,.1,3 --each ${EACH:-3}
