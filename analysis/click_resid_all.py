"""Reprojection error of every user click against its point (BA12 positions + the re-solved 57/87/88/89), BA12 cameras."""
import csv, ntpath, numpy as np
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
def proj(key, X):
    R, t, (f, cx, cy, kk) = seed[key]; q = R @ X + t; a, b = q[0] / q[2], q[1] / q[2]; d = 1 + kk * (a * a + b * b)
    return np.array([f * a * d + cx, f * b * d + cy]), q[2]
P = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{BA}/ba-points.csv", encoding="utf-8"))}
P.update({r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{S}/tri_now_57_87_88_89.csv", encoding="utf-8"))})
rows = list(csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")))
E = []
for r in rows:
    if len(r) < 4 or r[1].strip() not in P: continue
    key = ntpath.basename(r[0]).casefold()
    if key not in seed: continue
    uv, z = proj(key, P[r[1].strip()])
    E.append((r[1].strip(), ntpath.basename(r[0]), np.linalg.norm(uv - np.array([float(r[2]), float(r[3])])) if z > 0 else 1e4))
e = np.array([x[2] for x in E])
print(f"{len(E)} clicks with a BA12 camera on solved points; median {np.median(e):.1f} px; over 20 px: {(e > 20).sum()}, over 50 px: {(e > 50).sum()}, over 100 px: {(e > 100).sum()}")
from collections import Counter
c = Counter(x[0] for x in E if x[2] > 20)
print("points with clicks over 20 px:", ", ".join(f"{k.split()[-1]} ({v})" for k, v in c.most_common()))
