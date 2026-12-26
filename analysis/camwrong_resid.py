import csv, ntpath, sys, numpy as np
sys.path.insert(0, ".")
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
import tools_ba_cams as B
X, poses = B.load("work-rs-data2/control-mesh-ba12")
print(type(X), len(X), list(X.items())[:2] if isinstance(X, dict) else X[:2])
OVR = {r["point"]: np.array([float(r[c]) for c in "xyz"]) for r in csv.DictReader(open("work-rs-data2/shipsdf/cp_overrides_20261219.csv", encoding="utf-8"))}
P = dict(X); P.update(OVR)
def proj(key, Xw):
    R, t, (f, cx, cy, kk) = seed[key]; q = R @ Xw + t; a, b = q[0] / q[2], q[1] / q[2]; d = 1 + kk * (a * a + b * b)
    return np.array([f * a * d + cx, f * b * d + cy])
rows = list(csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")))
for key in sys.argv[1:]:
    res = []
    for r in rows:
        if len(r) < 4 or ntpath.basename(r[0]).casefold() != key or r[1].strip() not in P: continue
        uv = np.array([float(r[2]), float(r[3])]); e = proj(key, P[r[1].strip()]) - uv
        res.append((r[1].strip()[6:], uv[0], e[0], e[1], np.hypot(*e)))
    res.sort(key=lambda x: x[1])
    print(f"{key}: {len(res)} clicks, median {np.median([x[4] for x in res]):.1f} px, max {max(x[4] for x in res):.1f}")
    print("   " + "  ".join(f"{p}@{u:.0f}:({dx:+.0f},{dy:+.0f})" for p, u, dx, dy, _ in res))
