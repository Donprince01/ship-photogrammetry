"""Vertical cylinder fit: edges photo=u,v[,u2] (one or two silhouette edges at row v) + optional ring arc points ring:photo=u,v@z.
Prints the best centre/radius, per-edge residuals, and centre for fixed radii."""
import sys, json, numpy as np
sys.path.insert(0, ".")
from tools_sil_eval import read_cameras
from pathlib import Path
BA = Path("work-rs-data2/control-mesh-ba12")
ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8"))
cams = {c["name"]: c for c in read_cameras(BA)}
for n, e in ov.items():
    if n in cams:
        cams[n].update(R=np.array(e["R"]), t=np.array(e["t"]), fx=e["fx"], fy=e["fy"], cx=e["cx"], cy=e["cy"])
def cam(nm): return cams[[k for k in cams if k.startswith(nm)][0]]
def ray(c, u, v):
    return -c["R"].T @ c["t"], c["R"].T @ np.array([(u - c["cx"]) / c["fx"], (v - c["cy"]) / c["fy"], 1.0])
edges, rings = [], []
for a in sys.argv[1:]:
    if a.startswith("ring:"):
        nm, s = a[5:].split("="); uv, z = s.split("@"); u, v = map(float, uv.split(","))
        C, d = ray(cam(nm), u, v); s_ = (float(z) - C[2]) / d[2]; rings.append(((C + s_ * d)[:2], nm)); continue
    nm, s = a.split("="); vals = list(map(float, s.split(",")))
    v = vals[1] if len(vals) == 2 else vals[2]; us = [vals[0]] if len(vals) == 2 else [vals[0], vals[1]]
    for u in us:
        C, d = ray(cam(nm), u, v); dx = d[:2] / np.linalg.norm(d[:2]); edges.append((C[:2], np.array([-dx[1], dx[0]]), nm))
def resid(p):
    xc, yc, r, dr = p
    e = [abs(n @ (np.array([xc, yc]) - C)) - r for C, n, nm in edges]
    g = [np.linalg.norm(P - (xc, yc)) - (r + dr) for P, nm in rings]
    return np.array(e + g)
def solve(p, free):
    p = np.array(p, float)
    for _ in range(60):
        r0 = resid(p); J = np.zeros((len(r0), len(free)))
        for j, k in enumerate(free):
            dp = np.zeros(4); dp[k] = 1e-5; J[:, j] = (resid(p + dp) - r0) / 1e-5
        p[free] -= np.linalg.lstsq(J, r0, rcond=None)[0]
    return p
p = solve([19.8, 7.0, 0.55, 0.05], [0, 1, 2, 3] if rings else [0, 1, 2])
lab = [nm[:10] for C, n, nm in edges] + ["ring:" + nm[:6] for P, nm in rings]
print("centre x %.3f y %.3f  r %.3f  ring r+%.3f" % tuple(p), "\n  residuals m:", " ".join(f"{l}:{e:+.3f}" for l, e in zip(lab, resid(p))))
for rf in (0.5, 0.55, 0.6, 0.65):
    q = solve([p[0], p[1], rf, p[3]], [0, 1, 3] if rings else [0, 1])
    print(f"  r fixed {rf}: centre x {q[0]:.3f} y {q[1]:.3f}  rms {np.sqrt(np.mean(resid(q)**2)):.3f} m")
