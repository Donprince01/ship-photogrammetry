"""BA12 helpers: seed cameras (raw click pixels), BA12 points + today's 57/87 overrides, projection."""
import csv, sys, numpy as np
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry")
S = "C:/Projects/Turva-Photogrammetry/scratch"
_g = {}
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("\nrows = list(")[0], _g)
seed, src, ray_click, tri = _g["seed"], _g["src"], _g["ray_click"], _g["tri"]
import tools_ba_cams as B
X, poses = B.load("work-rs-data2/control-mesh-ba12")
P = dict(X)
P.update({r["point"]: np.array([float(r[c]) for c in "xyz"]) for r in csv.DictReader(open("work-rs-data2/shipsdf/cp_overrides_20261219.csv", encoding="utf-8"))})
def proj(key, Xw):
    R, t, (f, cx, cy, kk) = seed[key]; q = R @ Xw + t; a, b = q[0] / q[2], q[1] / q[2]; d = 1 + kk * (a * a + b * b)
    return np.array([f * a * d + cx, f * b * d + cy])
