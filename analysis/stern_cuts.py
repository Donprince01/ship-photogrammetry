"""Stern cuts of ShipSDF meshes (CPU): plan cut at the bumper height of CPs 3/7 (z 7.5) and a station cut through them
(x 4.8), several runs overlaid, CPs marked. Shows whether a run widens the whole bumper edge or makes a local bump.
usage: stern_cuts.py out.jpg run26,run28,run29 [z] [x]"""
import sys, numpy as np, cv2
import tools_shipsdf as T
from tools_sil_eval import read_obj
out, runs = sys.argv[1], sys.argv[2].split(",")
z0 = float(sys.argv[3]) if len(sys.argv) > 3 else 7.5; x0 = float(sys.argv[4]) if len(sys.argv) > 4 else 4.8
bp = T.read_ba_points("work-rs-data2/control-mesh-ba12")
cols = [(80, 200, 80), (0, 150, 255), (255, 220, 0), (255, 80, 255), (200, 200, 200)]
def cut(V, F, ax, v):
    d = V[:, ax] - v; s = d[F] > 0
    m = s.any(1) & ~s.all(1); Fm = F[m]; dm = d[Fm]; segs = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        e = (dm[:, a] > 0) != (dm[:, b] > 0)
        t = np.where(e, dm[:, a] / np.where(e, dm[:, a] - dm[:, b], 1), 0)
        P = V[Fm[:, a]] + (V[Fm[:, b]] - V[Fm[:, a]]) * t[:, None]
        segs.append((e, P))
    pts = np.zeros((len(Fm), 2, 3)); k = np.zeros(len(Fm), int)
    for e, P in segs:
        for i in np.nonzero(e)[0]:
            if k[i] < 2: pts[i, k[i]] = P[i]; k[i] += 1
    return pts[k == 2]
S = 90                                   # px per m
W1, H1 = int(16 * S), int(23 * S)        # plan: x -1.5..14.5 (right = bow), y -11.5..11.5 (up = port)
W2, H2 = int(23 * S), int(10 * S)        # station: y -11.5..11.5, z 3..13
img1 = np.full((H1, W1, 3), 20, np.uint8); img2 = np.full((H2, W2, 3), 20, np.uint8)
p1 = lambda x, y: (int((x + 1.5) * S), int((11.5 - y) * S)); p2 = lambda y, z: (int((y + 11.5) * S), int((13 - z) * S))
for g in range(-1, 15):
    cv2.line(img1, p1(g, -11.5), p1(g, 11.5), (45, 45, 45), 1)
for g in range(-11, 12):
    cv2.line(img1, p1(-1.5, g), p1(14.5, g), (45, 45, 45), 1); cv2.line(img2, p2(g, 3), p2(g, 13), (45, 45, 45), 1)
for g in range(3, 14):
    cv2.line(img2, p2(-11.5, g), p2(11.5, g), (45, 45, 45), 1)
for j, run in enumerate(runs):
    V, F = read_obj(f"work-rs-data2/shipsdf/{run}/sdf_final_straight.obj", False); V = np.asarray(V); F = np.asarray(F)
    keep = (V[F][:, :, 0].min(1) < 16)
    Fs = F[keep]
    c1 = cut(V, Fs, 2, z0); c2 = cut(V, Fs, 0, x0)
    for a, b in c1:
        cv2.line(img1, p1(a[0], a[1]), p1(b[0], b[1]), cols[j], 2, cv2.LINE_AA)
    for a, b in c2:
        cv2.line(img2, p2(a[1], a[2]), p2(b[1], b[2]), cols[j], 2, cv2.LINE_AA)
    yw = np.abs(np.r_[c2[:, 0, 1], c2[:, 1, 1]]); zw = np.r_[c2[:, 0, 2], c2[:, 1, 2]]
    band = np.abs(zw - z0) < 0.15
    print(f"{run}: station x {x0}: widest |y| within z {z0}+-0.15 = {yw[band].max() if band.any() else float('nan'):.2f} m; "
          f"plan cut at z {z0}: max |y| for x 3..7 = {np.abs(np.r_[c1[:,0,1], c1[:,1,1]][(np.r_[c1[:,0,0], c1[:,1,0]] > 3) & (np.r_[c1[:,0,0], c1[:,1,0]] < 7)]).max():.2f} m")
    cv2.putText(img1, run, (20, 40 + 40 * j), cv2.FONT_HERSHEY_SIMPLEX, 1.1, cols[j], 2)
for p in ("3", "7", "4", "8"):
    X = bp["point " + p]
    if abs(X[2] - z0) < 0.6:
        cv2.circle(img1, p1(X[0], X[1]), 9, (255, 255, 255), 2); cv2.putText(img1, p, (p1(X[0], X[1])[0] + 12, p1(X[0], X[1])[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    if abs(X[0] - x0) < 0.6:
        cv2.circle(img2, p2(X[1], X[2]), 9, (255, 255, 255), 2); cv2.putText(img2, p, (p2(X[1], X[2])[0] + 12, p2(X[1], X[2])[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
cv2.putText(img1, f"plan cut z = {z0} m (BA frame; right = bow, up = port; grid 1 m)", (20, H1 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2)
cv2.putText(img2, f"station cut x = {x0} m (looking forward; left = stbd)", (20, H2 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2)
img2 = cv2.resize(img2, (W1, int(H2 * W1 / W2)))
cv2.imwrite(out, np.vstack([img1, img2])); print("wrote", out)
