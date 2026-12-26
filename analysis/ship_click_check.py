"""The user's clicks as a check of camera sets: every control point is measured anew from its clicks with each set; how far do the clicks miss it?

usage (PYTHONPATH=.): python analysis/ship_click_check.py <tools_ship_ba.py solve>.npz [...]   (the run's own cameras are always shown first)"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import tools_points_cameras as PC
import tools_ship_ba as B
from step4_anchored_ba import ascii_name

p = np.load("work-rs-data2/ship-ba/prep.npz"); sets = [("run31", {str(n): (p["R"][i], p["C"][i], p["f"][i], p["c"][i]) for i, n in enumerate(p["names"])})]
for f in sys.argv[1:]:
    q = np.load(f); ok, tot = B.fit_counts(q) if "kind" in q.files else (np.full(len(q["names"]), 99),) * 2; sets.append((Path(f).stem, {str(n): (q["R"][i], q["C"][i], q["f"][i], q["c"][i]) for i, n in enumerate(q["names"]) if ok[i] >= 40}))
common = set.intersection(*[set(s) for _, s in sets]); cl = defaultdict(list)
for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8")):
    n = ascii_name(Path(r[0]).name)
    if n in common:
        cl[r[1]].append((n, *PC.rectify(n, float(r[2]), float(r[3]))))
out = {k: [] for k, _ in sets}; per = defaultdict(dict)
for k, S in sets:
    for pt, L in cl.items():
        if len(L) < 5:
            continue
        R, C, f, c = (np.array([S[n][j] for n, _, _ in L]) for j in range(4)); uv = np.array([(u, v) for _, u, v in L]); d = np.einsum("nji,nj->ni", R, np.c_[(uv - c) / f, np.ones(len(L))]); d /= np.linalg.norm(d, axis=1)[:, None]; P = np.eye(3)[None] - np.einsum("ni,nj->nij", d, d); w = np.ones(len(L))
        for _ in range(25):
            A = (P * w[:, None, None]).sum(0) + 1e-9 * np.eye(3); X = np.linalg.solve(A, (np.einsum("nij,nj->ni", P, C) * w[:, None]).sum(0)); z = np.einsum("ni,ni->n", X - C, d); m = z / f[:, 0]; e = np.linalg.norm(np.einsum("nij,nj->ni", P, X - C), axis=1); w = 1 / (1 + (e / m / 5) ** 2) ** 2 / m ** 2
        out[k].append(e / m); per[pt][k] = (100 * np.median(e), len(L))
print(f"{len(common)} photos, {sum(len(v) for v in cl.values())} clicks")
for k, _ in sets:
    v = np.concatenate(out[k]); print(f"{k:12s} clicks miss their point by {' / '.join(f'{x:.2f}' for x in np.quantile(v, [.25, .5, .75, .9]))} px (25/50/75/90 %); per point, median of the points {np.median([per[a][k][0] for a in per]):.1f} cm")
last = sets[-1][0]; ch = sorted(per, key=lambda a: per[a][last][0] - per[a]["run31"][0]); f = lambda a: f"{a.split()[1]}: {per[a]['run31'][0]:.0f} -> {per[a][last][0]:.0f} cm ({per[a][last][1]})"
print("most improved: " + ", ".join(f(a) for a in ch[:14])); print("worse: " + ", ".join(f(a) for a in ch[::-1][:10] if per[a][last][0] > per[a]["run31"][0]))
