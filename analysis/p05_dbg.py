import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"C:\Projects\Turva-Photogrammetry")
import tools_cp_propagate as P_, tools_cp_refine as R_

D = Path(r"C:\Projects\Turva-Photogrammetry\work-rs-data2\input\kzPVXWsR3RA_s000")
clk = {}
for l in open(r"C:\Projects\Turva-Photogrammetry\work-rs-data2\gcp_curate3\p05\cp_p05.csv", encoding="utf-8"):
    p = [q.strip() for q in l.split(",")]
    if p[1] == "point 5" and "kzPVX" in p[0]:
        clk[Path(p[0]).stem] = (float(p[2]), float(p[3]))
print(sorted(clk))
cache = {}
for s, d in [(9, 6), (9, 7), (8, 6), (11, 12)]:
    sp, tp = D / f"kzPVXWsR3RA_s000_{s:04d}.jpg", D / f"kzPVXWsR3RA_s000_{d:04d}.jpg"
    if sp.stem not in clk: print("no click", sp.stem); continue
    u, v = clk[sp.stem]
    sh = P_.shift(sp, tp, cache)
    print(s, "->", d, "shift", sh)
    if sh is None: continue
    src, dst = R_.prep(sp, cache), R_.prep(tp, cache)
    fw = P_.track(src, u, v, dst, u + sh[0], v + sh[1])
    print("  fw", fw)
    if fw is None: continue
    bw = P_.track(dst, fw[0], fw[1], src, u, v)
    print("  bw", bw, "click", (u, v), "ncc", P_.ncc_at(src, u, v, dst, fw[0], fw[1]))

import cv2
print("--- wide search, no shift")
for s, d in [(9, 6), (9, 7), (8, 6), (11, 12), (9, 8)]:
    sp, tp = D / f"kzPVXWsR3RA_s000_{s:04d}.jpg", D / f"kzPVXWsR3RA_s000_{d:04d}.jpg"
    u, v = clk[sp.stem]
    a, sa = R_.prep(sp, cache); b, sb = R_.prep(tp, cache)
    ui, vi = int(round(u * sa)), int(round(v * sa))
    for rp in (20, 32):
        patch = a[vi - rp:vi + rp + 1, ui - rp:ui + rp + 1]
        R = 70
        area = b[vi - rp - R:vi + rp + R + 1, ui - rp - R:ui + rp + R + 1]
        r = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
        _, best, _, (px, py) = cv2.minMaxLoc(r)
        r2 = r.copy(); r2[max(0, py - 3):py + 4, max(0, px - 3):px + 4] = -1
        print(s, "->", d, "rp", rp, "best", round(best, 3), "second", round(r2.max(), 3), "move", px - R, py - R)

from tools_auto_cp import imread_u
def blue(p):
    I = imread_u(p).astype(np.float32); s = 1920 / I.shape[1]
    I = cv2.resize(I, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    b = I[..., 0] - np.maximum(I[..., 1], I[..., 2]) * 0.5 - I[..., 2] * 0.5
    g = cv2.cvtColor(I, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(b, (0, 0), 1.0), g, s
print("--- blueness")
for s_, d in [(9, 6), (9, 7), (8, 6), (11, 12), (9, 8), (3, 1), (13, 15)]:
    sp, tp = D / f"kzPVXWsR3RA_s000_{s_:04d}.jpg", D / f"kzPVXWsR3RA_s000_{d:04d}.jpg"
    u, v = clk[sp.stem]
    A, Ag, sa = blue(sp); B, Bg, sb = blue(tp)
    ui, vi = int(round(u * sa)), int(round(v * sa))
    for rp in (24, 40):
        patch = A[vi - rp:vi + rp + 1, ui - rp:ui + rp + 1]
        R = 70
        area = B[vi - rp - R:vi + rp + R + 1, ui - rp - R:ui + rp + R + 1]
        r = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
        _, best, _, (px, py) = cv2.minMaxLoc(r)
        r2 = r.copy(); r2[max(0, py - 4):py + 5, max(0, px - 4):px + 5] = -1
        print(s_, "->", d, "rp", rp, "best", round(best, 3), "second", round(r2.max(), 3), "move", px - R, py - R)
