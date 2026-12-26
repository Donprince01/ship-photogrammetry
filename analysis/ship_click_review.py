"""Clicks that are probably wrong: the photo's own matched details fit, also those near the point (so its camera is right there),
the point is well measured by the other clicks, but this click misses it by far. A list for the user to look at; nothing is changed.

usage (PYTHONPATH=.): python analysis/ship_click_review.py <tools_ship_ba.py solve>.npz <out.csv> [--px 12] [--cm 30]"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import tools_points_cameras as PC
import tools_ship_ba as B
from step4_anchored_ba import ascii_name

ap = argparse.ArgumentParser(); ap.add_argument("solve"); ap.add_argument("out"); ap.add_argument("--px", type=float, default=12); ap.add_argument("--cm", type=float, default=30); ap.add_argument("--near", type=float, default=12, help="m: details this close to the point must fit too"); ap.add_argument("--min-near", type=int, default=12); o = ap.parse_args()
z = np.load(o.solve); z = {k: z[k] for k in z.files}; good, tot = B.fit_counts(z); cam = {str(n): (z["R"][i], z["C"][i], z["f"][i], z["c"][i], int(good[i]), float(good[i] / max(1, tot[i]))) for i, n in enumerate(z["names"])}; cl = defaultdict(list)
# details seen in more than one shot that fit in the photo, per photo: only these say that the camera is right at that part of the ship
nt = int(z["ntracks"]); sid = np.unique([B.scene_of(str(n)) for n in z["names"]], return_inverse=True)[1]; key = np.unique(z["pt"].astype(np.int64) * 1000 + sid[z["ph"]]); ns_ = np.bincount(key // 1000, minlength=len(z["X"])); k_ = (z["kind"] == 0) & (ns_[z["pt"]] > 1); ph_, pt_ = z["ph"][k_], z["pt"][k_]
q_ = np.einsum("nij,nj->ni", z["R"][ph_], z["X"][pt_] - z["C"][ph_]); e_ = np.linalg.norm(z["f"][ph_] * q_[:, :2] / q_[:, 2:] + z["c"][ph_] - z["uv"][k_], axis=1); tied = {str(n): z["X"][pt_[(ph_ == i) & (e_ < 3)]] for i, n in enumerate(z["names"])}
for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8")):
    n = ascii_name(Path(r[0]).name)
    if n in cam and cam[n][4] >= 60 and cam[n][5] > .5: cl[r[1]].append((n, *PC.rectify(n, float(r[2]), float(r[3])), r[0], float(r[2]), float(r[3])))
rows, weak, loose = [], [], 0
for pt, L in cl.items():
    if len(L) < 6: continue
    R, C, f, c = (np.array([cam[t[0]][j] for t in L]) for j in range(4)); uv = np.array([t[1:3] for t in L]); d = np.einsum("nji,nj->ni", R, np.c_[(uv - c) / f, np.ones(len(L))]); d /= np.linalg.norm(d, axis=1)[:, None]; P = np.eye(3)[None] - np.einsum("ni,nj->nij", d, d); sh = np.array([B.scene_of(t[0]) for t in L]); cnt = Counter(sh); w0 = np.array([1 / np.sqrt(cnt[s]) for s in sh]); w = w0
    for k in range(60):
        X = np.linalg.solve((P * w[:, None, None]).sum(0) + 1e-9 * np.eye(3), (np.einsum("nij,nj->ni", P, C) * w[:, None]).sum(0)); m = np.einsum("ni,ni->n", X - C, d) / f[:, 0]; e = np.linalg.norm(np.einsum("nij,nj->ni", P, X - C), axis=1); cut = max(3, 30 * .85 ** k); w = w0 / (1 + (e / m / cut) ** 2) ** 2 / m ** 2
    q = np.einsum("nij,nj->ni", R, X - C); uu = f * q[:, :2] / q[:, 2:] + c; px = np.linalg.norm(uu - uv, axis=1); fit = px < 5; ns = len(set(sh[fit]))
    if ns < 3: weak.append((pt, len(L), ns, round(100 * float(np.median(e))))); continue
    for i in np.flatnonzero((px > o.px) & (100 * e > o.cm)):
        T = tied[L[i][0]]; nn = int((np.linalg.norm(T - X, axis=1) < o.near).sum()) if len(T) else 0; loose += nn < o.min_near
        if nn < o.min_near: continue
        nb = [j for j in range(len(L)) if sh[j] == sh[i] and j != i]; rows.append((pt, L[i][0], L[i][3], round(L[i][4], 1), round(L[i][5], 1), *[round(float(v), 1) for v in PC.unrectify(L[i][0], *uu[i])], round(float(px[i]), 1), round(100 * float(e[i])), int(fit.sum()), ns, sum(fit[j] for j in nb), len(nb)))
rows.sort(key=lambda r: (r[0], r[1])); open(o.out, "w", encoding="utf-8", newline="").write("")
with open(o.out, "w", encoding="utf-8-sig", newline="") as h:
    w = csv.writer(h); w.writerow(["point", "photo", "path", "click u", "click v", "expected u", "expected v", "miss px", "miss cm", "clicks of this point that fit", "in shots", "fit in the same shot", "others in the same shot"]); w.writerows(rows)
print(f"{sum(len(v) for v in cl.values())} clicks in photos whose camera fits; {len(rows)} probably wrong (more than {o.px:.0f} px and {o.cm:.0f} cm) in {len({r[1] for r in rows})} photos -> {o.out}")
print(f"{loose} more miss by as much, but no matched details near the point confirm the camera there: not listed")
print("by point: " + ", ".join(f"{a.split()[-1]}: {b}" for a, b in Counter(r[0] for r in rows).most_common(20))); print("by shot: " + ", ".join(f"{a[:34]}: {b}" for a, b in Counter(B.scene_of(r[1]) for r in rows).most_common(14)))
print("points that no three shots agree on: " + (", ".join(f"{a.split()[-1]} ({b} clicks, {c} shots, {d} cm)" for a, b, c, d in weak) or "none"))
