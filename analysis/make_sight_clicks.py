"""Copy of the user's clicks for training sight lines: only clicks within 20 px of their point's solved position
(BA12 cameras, BA12 points + overrides). The user's clicks_manual.csv is only read."""
import csv, ntpath, sys, numpy as np
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
out, ovr, lim = sys.argv[1], sys.argv[2], float(sys.argv[3])
def proj(key, X):
    R, t, (f, cx, cy, kk) = seed[key]; q = R @ X + t; a, b = q[0] / q[2], q[1] / q[2]; d = 1 + kk * (a * a + b * b)
    return np.array([f * a * d + cx, f * b * d + cy]), q[2]
P = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{BA}/ba-points.csv", encoding="utf-8"))}
P.update({r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(ovr, encoding="utf-8"))})
raw = open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig").read().splitlines()
keep, n_cam, n_bad = [], 0, 0
for l in raw:
    r = l.split(",")
    if len(r) < 4 or r[1].strip() not in P: continue
    key = ntpath.basename(r[0]).casefold()
    if key not in seed: continue
    n_cam += 1
    uv, z = proj(key, P[r[1].strip()])
    if z > 0 and np.linalg.norm(uv - np.array([float(r[2]), float(r[3])])) <= lim: keep.append(l)
    else: n_bad += 1
open(out, "w", encoding="utf-8", newline="\n").write("\n".join(keep) + "\n")
print(f"{n_cam} clicks on solved points with a BA12 camera; kept {len(keep)}, left out {n_bad} (> {lim:.0f} px) -> {out}")
