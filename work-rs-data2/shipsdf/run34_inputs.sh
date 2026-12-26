#!/bin/bash
# run34_inputs.sh   (25 Dec 2026): run 33's surface points and open space plus the extra points of the weak areas (ship-points/p6) and RealityScan's
# measured surface outside the recesses where the matched points agree with it. On the processor.
cd /c/Projects/Turva-Photogrammetry; export PYTHONPATH=. CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=3; PY=.venv/Scripts/python.exe; PP=work-rs-data2/ship-points; S=work-rs-data2/shipsdf; O=$S/run34_inputs; mkdir -p $O
$PY tools_ship_points.py merge --sets $PP/p3/points.npz,$PP/p4x/points.npz,$PP/p6/points_grown.npz --out $PP/p7 || exit 1
$PY - <<'PYEOF' || exit 1
import os, numpy as np
z = np.load("work-rs-data2/ship-points/p7/points.npz"); z = {f: z[f] for f in z.files}; k = z["set"] == 2
t = np.load("work-rs-data2/ship-points/p3/points.npz"); T = t["op"] % 10 == 0; to, tc, tuv = t["op"][T], t["oc"][T], t["ouv"][T]; same = np.zeros(len(z["X"]), int); q0 = k[z["op"]]; zo, zc, zuv = z["op"][q0], z["oc"][q0], z["ouv"][q0]      # the same details as the test points must not come back in through the new set
for c in np.unique(zc):
    a, b = np.flatnonzero(zc == c), np.flatnonzero(tc == c)
    if not len(b): continue
    g = {}
    for j, (x, y) in enumerate((tuv[b] // 4).astype(int).tolist()): g.setdefault((x, y), []).append(j)
    for i, (x, y) in zip(a, (zuv[a] // 4).astype(int).tolist()):
        n = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in g.get((x + dx, y + dy), ())]
        if n and np.hypot(*(tuv[b[n]] - zuv[i]).T).min() < 4: same[zo[i]] += 1
cnt = np.bincount(zo, minlength=len(z["X"])); twin = k & (same >= np.maximum(2, .25 * cnt)); print(f"{int(twin.sum())} of {int(k.sum())} new points show the same detail as a test point: left out"); k = k & ~twin; new = np.cumsum(k) - 1; q = k[z["op"]]; os.makedirs("work-rs-data2/ship-points/p6x", exist_ok=True)
np.savez("work-rs-data2/ship-points/p6x/points.npz", **{f: z[f][k] for f in ("X", "sd", "n_ph", "n_sc", "err", "col")}, op=new[z["op"][q]], oc=z["oc"][q], ouv=z["ouv"][q], names=z["names"]); X, sd = z["X"][k], z["sd"][k].max(1)
import tools_ship_points as SP
print(f"p6x: {k.sum()} new points, {int((sd < .07).sum())} better than 7 cm, {int(((z['n_sc'][k] >= 2) & (sd < .07)).sum())} of them from two shots or more")
P = z["X"][z["set"] < 2]
for n, b in {**SP.AREAS, **SP.RECESS}.items(): b = np.array(b, float).reshape(3, 2); f = lambda Y: ((Y >= b[:, 0]) & (Y <= b[:, 1])).all(1); print(f"   {n:13s} had {f(P).sum():6d}, new {f(X).sum():6d}, of these under 7 cm {int((f(X) & (sd < .07)).sum()):5d}")
PYEOF
$PY tools_tie_planes.py work-rs-data2/ship-ba/r3/sol3.npz $PP/p6x/points.npz $O/ties_p6x.npz --trust $S/run32_inputs/photo_trust_ba13.txt --holdout 10 --dev cpu --batch 400 | tail -n 5 || exit 1
$PY - <<'PYEOF' || exit 1
import argparse, numpy as np, tools_ship_points as SP, tools_ship_rs as RS
A, B = np.load("work-rs-data2/shipsdf/run33_inputs/ties_run33_rs.npz"), np.load("work-rs-data2/shipsdf/run34_inputs/ties_p6x.npz")
D = {k: np.concatenate([A[k], B[k].astype(A[k].dtype)]) for k in A.files if k in B.files}; np.savez_compressed("work-rs-data2/shipsdf/run34_inputs/ties_run34_a.npz", **D); print("surface points", len(A["X"]), "+", len(B["X"]))
PYEOF
$PY tools_ship_rs.py dense --tag v_base --boxes $S/run34_boxes.json --near p4x,p6x --cell .1 --base $O/ties_run34_a.npz --out $O/ties_run34.npz || exit 1
$PY tools_ship_air.py --points $PP/p3 --points $PP/p4x --points $PP/p6x --skip-every 10 --out $O/prior_run34.npz --workers 3 --ties $S/run32_inputs/ties_ba13.npz,$S/run33_inputs/ties_p3.npz,$O/ties_p6x.npz | tail -n 4
echo "inputs of run 34 ready"; ls -la $O
