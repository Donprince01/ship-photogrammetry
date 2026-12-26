"""Fit an ellipse to the painted circle on the helideck of run11 (BA frame): is the model stretched along or across?"""
import numpy as np
S = "C:/Projects/Turva-Photogrammetry/scratch/"
A = np.load(S + "heli_pts.npy"); P, c = A[:, :3], A[:, 3:]
br = c.mean(1); sat = c.max(1) - c.min(1)
dx, dy = P[:, 0] - 87.3, P[:, 1]
r = np.hypot(dx, dy)
def fit(sel):
    x, y = P[sel, 0], P[sel, 1]
    D = np.c_[x * x, x * y, y * y, x, y, np.ones_like(x)]
    _, _, Vt = np.linalg.svd(D, full_matrices=False); a, b, cc, d, e, f = Vt[-1]
    M = np.array([[a, b / 2], [b / 2, cc]]); x0 = np.linalg.solve(2 * M, [-d, -e])
    k = -(f + 0.5 * (d * x0[0] + e * x0[1]))
    w, U = np.linalg.eigh(M / k); ax = 1 / np.sqrt(w)
    i = np.argmax(np.abs(U[0]))                          # axis closest to x
    return x0, ax[i], ax[1 - i], np.degrees(np.arctan2(U[1, i], U[0, i]))
for thr in (150, 170, 190):
    sel = (br > thr) & (sat < 60) & (r > 2.6) & (r < 4.8) & (np.abs(dy) > 0.5)
    x0, ax_x, ax_y, ang = fit(sel)
    # robust refit: drop points far from the first ellipse
    xx, yy = P[:, 0] - x0[0], P[:, 1] - x0[1]
    q = np.sqrt((xx / ax_x) ** 2 + (yy / ax_y) ** 2)
    sel2 = sel & (np.abs(q - 1) < 0.06)
    x0, ax_x, ax_y, ang = fit(sel2)
    print(f"brightness > {thr}: {sel.sum()} -> {sel2.sum()} pts; centre x {x0[0]:.2f} y {x0[1]:+.2f}; semi-axis along x {ax_x:.3f}, across {ax_y:.3f} m; ratio x/y {ax_x/ax_y:.4f}; tilt {ang:+.1f} deg")
# also per quadrant radius from the centre (white points), as a check
sel = (br > 170) & (sat < 60) & (r > 2.6) & (r < 4.8)
ang = np.degrees(np.arctan2(dy, dx))
for a0 in range(-180, 180, 30):
    s = sel & (ang >= a0) & (ang < a0 + 30)
    if s.sum() > 20: print(f"  angle {a0:4d}..{a0+30:4d}: median radius {np.median(r[s]):.3f} m  ({s.sum()} pts)")
