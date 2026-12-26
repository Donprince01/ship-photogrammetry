"""47/48: refine the deck-plane projection in the aerial pohjantahden frames against the user's click (s012_0005)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, r"C:\Projects\Turva-Photogrammetry")
import tools_cp_crossref as X_, tools_save_analyse as T
from tools_gcp_from_hull import read_cam
from tools_cp_add_side import blueness

G = T.G.resolve(); out = G / "t6_out"
meta = json.load(open(G / "p05/p4748_meta.json"))
n = np.array([0.003, 0.03, -1.0]); n /= np.linalg.norm(n)
XS = {"point 47": np.array([4.81, -44.09, 10.8]), "point 48": np.array([-4.79, -43.68, 10.72])}
REF = r"C:\Projects\Turva-Photogrammetry\work-rs-data2\input\pohjantahden_full_s012\pohjantahden_full_s012_0005.jpg"
cam = lambda p: read_cam(out / "cams" / Path(p).relative_to(X_.W).with_suffix(".xmp"))
cr = cam(REF)
Ir, gr = X_.Img.get(Path(REF)); hr, wr = Ir.shape[:2]; Kr = X_.K_of(cr, wr, hr)
rows, tiles = [], []
for pt, path, u0, v0, s in meta:
    if "pohjantahden" not in path or Path(path).name == Path(REF).name: continue
    ct = cam(path); It, gt = X_.Img.get(Path(path)); h, w = It.shape[:2]; Kt = X_.K_of(ct, w, h)
    X = XS[pt]
    sc = max(w, h) / 1920; r, R = int(round(24 * sc)), int(round(8 * sc))
    ui, vi = int(round(u0)), int(round(v0))
    patch = X_.warp_ref(gr, cr, Kr, ct, Kt, X, n, ui, vi, r)
    if np.isnan(patch).any(): continue
    area = gt[vi - r - R:vi + r + R + 1, ui - r - R:ui + r + R + 1]
    res = cv2.matchTemplate(area, patch.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _, best, _, (px, py) = cv2.minMaxLoc(res)
    mu, mv = ui - R + px, vi - R + py
    ok = best >= 0.6 and np.hypot(mu - u0, mv - v0) / sc <= 6
    print(pt, Path(path).stem, round(best, 2), "move", round(mu - u0, 1), round(mv - v0, 1), "OK" if ok else "skip")
    if not ok: continue
    rows.append(f"{path}, {pt}, {mu:.2f}, {mv:.2f}")
    J = cv2.copyMakeBorder(It, 50, 50, 50, 50, cv2.BORDER_CONSTANT)
    c = cv2.resize(J[int(mv):int(mv) + 100, int(mu):int(mu) + 100], (300, 300), interpolation=cv2.INTER_CUBIC)
    cv2.drawMarker(c, (150, 150), (0, 0, 255), cv2.MARKER_CROSS, 18, 1)
    cv2.putText(c, f"{pt[-2:]} {Path(path).stem[-22:]}", (2, 292), 0, 0.42, (0, 255, 255), 1)
    tiles.append(c)
for pt, (u, v) in (("point 47", (1179.51, 482.83)), ("point 48", (1143.49, 420.78))):
    J = cv2.copyMakeBorder(Ir, 50, 50, 50, 50, cv2.BORDER_CONSTANT)
    c = cv2.resize(J[int(v):int(v) + 100, int(u):int(u) + 100], (300, 300), interpolation=cv2.INTER_CUBIC)
    cv2.drawMarker(c, (150, 150), (0, 255, 0), cv2.MARKER_CROSS, 18, 1)
    cv2.putText(c, f"{pt[-2:]} YOUR CLICK s012_0005", (2, 292), 0, 0.42, (0, 255, 0), 1)
    tiles.insert(0, c)
while len(tiles) % 8: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(str(G / "p05/p4748_new.jpg"), np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]))
open(G / "p05/p4748_rows.csv", "w", encoding="utf-8").write("\n".join(rows) + "\n")
print(len(rows), "clicks")
