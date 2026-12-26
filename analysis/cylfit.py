"""Fit a vertical cylinder (xc, yc, r) to silhouette edge pixels: cylfit.py photo=uL,uR,v [...]"""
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
lines = []          # (C_xy, n_xy unit normal of the tangent line, side)
for a in sys.argv[1:]:
    nm, s = a.split("="); uL, uR, v = map(float, s.split(","))
    c = cams[[k for k in cams if k.startswith(nm)][0]]
    C = -c["R"].T @ c["t"]
    for side, u in ((-1, uL), (1, uR)):
        d = c["R"].T @ np.array([(u - c["cx"]) / c["fx"], (v - c["cy"]) / c["fy"], 1.0])
        dx = d[:2] / np.linalg.norm(d[:2]); n = np.array([-dx[1], dx[0]])
        lines.append((C[:2], n, nm))
def resid(p):
    xc, yc, r = p
    out = []
    for C, n, nm in lines:
        out.append(abs(n @ (np.array([xc, yc]) - C)) - r)
    return np.array(out)
p = np.array([19.5, 7.0, 0.55])
for _ in range(50):
    r0 = resid(p); J = np.zeros((len(r0), 3))
    for k in range(3):
        dp = np.zeros(3); dp[k] = 1e-5; J[:, k] = (resid(p + dp) - r0) / 1e-5
    p = p - np.linalg.lstsq(J, r0, rcond=None)[0]
print("centre x %.3f y %.3f  r %.3f" % tuple(p), " residuals m:", " ".join(f"{nm[:10]}:{e:+.3f}" for (C, n, nm), e in zip(lines, resid(p))))
# fixed radius variants
for rf in (0.5, 0.55, 0.6):
    q = np.array([p[0], p[1]])
    for _ in range(50):
        f = lambda q: resid([q[0], q[1], rf]); r0 = f(q); J = np.zeros((len(r0), 2))
        for k in range(2):
            dq = np.zeros(2); dq[k] = 1e-5; J[:, k] = (f(q + dq) - r0) / 1e-5
        q = q - np.linalg.lstsq(J, r0, rcond=None)[0]
    print(f"r fixed {rf}: centre x {q[0]:.3f} y {q[1]:.3f}  rms {np.sqrt(np.mean(f(q)**2)):.3f} m")
