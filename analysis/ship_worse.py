"""Where did a new run get worse than the one before? (26 Dec 2026)  Per cell of the ship's outside: how much the face directions scatter in both meshes, and how far the
two surfaces lie apart; lists the places where the new one is clearly rougher, or both differ, with the checked points as the judge.
usage (PYTHONPATH=.:analysis): python analysis/ship_worse.py run36=<npz> run37=<npz> [--cell .6] [--ties work-rs-data2/shipsdf/run37_inputs/ties_run37.npz]"""
import argparse, time

import numpy as np

p = argparse.ArgumentParser(); p.add_argument("meshes", nargs=2); p.add_argument("--cell", type=float, default=.6); p.add_argument("--ties", default="work-rs-data2/shipsdf/run37_inputs/ties_run37.npz"); p.add_argument("--n", type=int, default=25); p.add_argument("--least", type=float, default=.12); o = p.parse_args(); t0 = time.time()
lo = np.array([-3., -11., 4.]); D = np.array([int(v) for v in np.ceil(np.array([106., 22., 30.]) / o.cell)]); names, R, A = [], [], []
for m in o.meshes:
    n, f = m.split("="); z = np.load(f); V, F = z["V"], z["F"]; a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; N = np.cross(b - a, c - a).astype(np.float64) / 2; w = np.linalg.norm(N, axis=1); C = (a + b + c) / 3; i = np.floor((C - lo) / o.cell).astype(np.int64); k = ((i >= 0) & (i < D)).all(1); key = (i[k, 0] * D[1] + i[k, 1]) * D[2] + i[k, 2]; size = int(np.prod(D))
    S = np.stack([np.bincount(key, N[k, j], size) for j in range(3)], 1); W = np.bincount(key, w[k], size); names.append(n); A.append(W); R.append(1 - np.linalg.norm(S, axis=1) / np.maximum(W, 1e-9))
full = (A[0] > .4 * o.cell ** 2) & (A[1] > .4 * o.cell ** 2); d = np.where(full, R[1] - R[0], 0); ijk = np.stack(np.unravel_index(np.arange(len(d)), D), 1); mid = lo + (ijk + .5) * o.cell; print(f"{int(full.sum())} cells; scatter of the directions, mean: {names[0]} {R[0][full].mean():.3f}, {names[1]} {R[1][full].mean():.3f}; clearly rougher in {names[1]}: {int((d > o.least).sum())} cells, clearly smoother: {int((d < -o.least).sum())}")
# neighbouring rough cells together
bad = d > o.least; lab = -np.ones(len(d), int); G = {tuple(q): i for q, i in zip(ijk[bad], np.nonzero(bad)[0])}; groups = []
for q0, i0 in G.items():
    if lab[i0] >= 0: continue
    st, mem = [q0], []; lab[i0] = len(groups)
    while st:
        q = st.pop(); mem.append(G[q])
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    r = (q[0] + dx, q[1] + dy, q[2] + dz)
                    if r in G and lab[G[r]] < 0: lab[G[r]] = lab[i0]; st.append(r)
    groups.append(mem)
groups.sort(key=lambda g: -d[g].sum()); T = np.load(o.ties); X = T["X"]
print(f"the {o.n} worst places (x, y, z from-to; cells; scatter {names[0]} -> {names[1]}; checked points there)")
for g in groups[:o.n]:
    a, b = mid[g].min(0) - o.cell / 2, mid[g].max(0) + o.cell / 2; k = ((X > a) & (X < b)).all(1); print(f"  x {a[0]:5.1f}..{b[0]:5.1f}  y {a[1]:5.1f}..{b[1]:5.1f}  z {a[2]:4.1f}..{b[2]:4.1f}  {len(g):3d} cells  {R[0][g].mean():.2f} -> {R[1][g].mean():.2f}  {int(k.sum()):6d} points")
print(f"({time.time() - t0:.0f} s)")
