# vertical-line hits of the final meshes at control points: vline.py run_a run_b pt pt ...
import sys, csv, numpy as np
from pathlib import Path
from tools_sil_eval import read_obj
ba = "work-rs-data2/control-mesh-ba12"
pts = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(Path(ba) / "ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
runs = sys.argv[1:3]; ids = sys.argv[3:]
meshes = {}
for r in runs:
    V, F = read_obj(f"work-rs-data2/shipsdf/{r}/sdf_final.obj", False)
    meshes[r] = (np.asarray(V, np.float64), np.asarray(F))
def hits(V, F, x, y):
    T = V[F]                                   # (n,3,3)
    lo = T[:, :, :2].min(1); hi = T[:, :, :2].max(1)
    m = (lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 1] <= y) & (hi[:, 1] >= y)
    T = T[m]; out = []
    for t in T:
        a, b, c = t
        d = np.array([x, y]); v0 = c[:2] - a[:2]; v1 = b[:2] - a[:2]; v2 = d - a[:2]
        den = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(den) < 1e-12: continue
        u = (v2[0] * v1[1] - v1[0] * v2[1]) / den; w = (v0[0] * v2[1] - v2[0] * v0[1]) / den
        if u >= 0 and w >= 0 and u + w <= 1:
            z = a[2] + u * (c[2] - a[2]) + w * (b[2] - a[2])
            n = np.cross(b - a, c - a); out.append((z, "up" if n[2] > 0 else "dn"))
    return sorted(out, key=lambda h: -h[0])
for i in ids:
    p = pts[f"point {i}"] if f"point {i}" in pts else pts[i]
    print(f"point {i}: x {p[0]:.2f} y {p[1]:.2f} z {p[2]:.2f}")
    for r in runs:
        V, F = meshes[r]
        d = np.sqrt(((V - p) ** 2).sum(1)).min()
        h = hits(V, F, p[0], p[1])
        print(f"   {r}: nearest vertex {d*100:5.1f} cm | surfaces on the vertical line (z, facing): " + ", ".join(f"{z:.2f} {s}" for z, s in h[:8]))
