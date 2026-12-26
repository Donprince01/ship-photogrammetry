"""Checked lines of sight for the ship's training (tools_shipsdf.py --sight-npz).  (25 Dec 2026)

A photo that shows a checked point proves that nothing solid stands between them. Takes the point sets of tools_ship_points.py and tools_ship_dense.py and
writes, for up to --each photos per point: the point, the photo, and how far before the point the line ends (its error in depth).

usage: python tools_ship_sight.py <out.npz> <point folder>,<m before the point>[,least photos[,least video shots[,skip every n-th point]]] ... [--each 4]"""
import argparse
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("sets", nargs="+"); ap.add_argument("--each", type=int, default=4); o = ap.parse_args(); r = np.random.default_rng(0); A, I, M, names = [], [], [], {}
for a in o.sets:
    f, m, *q = a.split(","); least, shots, skip = ([int(v) for v in q] + [3, 1, 0][len(q):]); z = np.load(Path(f) / "points.npz"); z = {k: z[k] for k in ("X", "op", "oc", "names", "n_ph", "n_sc")}; ok = np.isfinite(z["X"]).all(1) & (z["n_ph"] >= least) & (z["n_sc"] >= shots)
    if skip:                                          # the held-back points stay out; they are every n-th of the first set (p3) in p7
        n3 = len(np.load("work-rs-data2/ship-points/p3/points.npz")["n_ph"]); i = np.arange(len(ok)); ok &= ~((i % skip == 0) & (i < n3))
    k = r.permutation(np.flatnonzero(ok[z["op"]])); k = k[np.argsort(z["op"][k], kind="stable")]; st = np.flatnonzero(np.r_[True, z["op"][k][1:] != z["op"][k][:-1]]); rank = np.arange(len(k)) - np.repeat(st, np.diff(np.r_[st, len(k)])); k = k[rank < o.each]
    ix = np.array([names.setdefault(str(n), len(names)) for n in z["names"]]); A.append(z["X"][z["op"][k]].astype(np.float32)); I.append(ix[z["oc"][k]]); M.append(np.full(len(k), float(m), np.float32)); print(f"{f}: {int(ok.sum())} points, {len(k)} lines, ending {m} m before the point")
np.savez(o.out, X=np.concatenate(A), photo=np.concatenate(I), m=np.concatenate(M), names=np.array(list(names))); print(f"wrote {o.out}: {sum(map(len, A))} lines from {len(np.unique(np.concatenate(I)))} photos")
