"""How open are the recesses? For every measured opening: how deep one can look in before the first solid, square to the hull.
Networks and meshes are only looked at, the outlines are not used for anything else.
usage (PYTHONPATH=.): python analysis/ship_openings.py <out.jpg> <label>=<run folder or mesh npz with V, F> ... """
import sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
# outline (x, z) and the outer wall |y| = a + b * (z - z0)
OPEN = {"lifeboat bay": (1, [(44.83, 15.298), (44.816, 10.325), (37.489, 10.307), (37.566, 15.276)]), "port slot": (1, [(27.4, 9.645), (36.481, 9.694), (36.508, 8.793), (39.7, 8.688), (40.4, 8.0), (39.8, 7.5), (27.4, 7.5)]), "starboard slot": (-1, [(35.127, 10.8), (35.184, 8.821), (39.6, 8.684), (40.3, 8.0), (39.7, 7.5), (35.15, 7.5)]), "walkway port": (1, [(68.889, 18.23), (70.887, 16.136), (67.285, 16.162), (66.171, 16.304), (65.151, 16.721), (64.259, 16.867), (63.592, 17.402), (62.683, 18.145)]), "walkway starboard": (-1, [(68.392, 18.077), (70.625, 16.093), (67.855, 16.084), (66.027, 16.432), (64.963, 16.618), (63.64, 16.883), (62.74, 17.149), (62.033, 17.69), (60.982, 18.061)])}
WALL = {"lifeboat bay": ((10.3, 8.975), (15.3, 8.52)), "port slot": ((7.4, 9.04), (9.7, 9.0)), "starboard slot": ((7.4, 8.97), (10.8, 8.95)), "walkway port": ((16.1, 8.3), (18.2, 8.2)), "walkway starboard": ((16.1, 8.32), (18.1, 8.2))}
STEP, OUT, IN = .08, .3, 3.2


def main():
    out, mods = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]; L = []
    for n, f in mods:
        if f.endswith(".npz"):
            from tools_ship_rs_depth import surface_samples
            L.append((n, surface_samples(f, per_m2=900)))
        else:
            from ship_edges import Outer
            L.append((n, Outer(f)))
    rows, tab = [], []
    for name, (side, poly) in OPEN.items():
        P = np.array(poly); x0, z0 = P.min(0) - .3; x1, z1 = P.max(0) + .3; X, Z = np.meshgrid(np.arange(x0, x1, STEP), np.arange(z0, z1, STEP)); (za, wa), (zb, wb) = WALL[name]; W = wa + (Z - za) * (wb - wa) / (zb - za); m = np.zeros(X.shape, np.uint8); cv2.fillPoly(m, [np.round((P - (x0, z0)) / STEP).astype(np.int32)], 1); m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0; row, line = [], f"{name:20s}"
        for n, S in L:
            if isinstance(S, np.ndarray):
                k = (S[:, 0] > x0) & (S[:, 0] < x1) & (S[:, 2] > z0) & (S[:, 2] < z1) & (S[:, 1] * side > 3); q = S[k]; i, j = ((q[:, 2] - z0) / STEP + .5).astype(int), ((q[:, 0] - x0) / STEP + .5).astype(int); ok = (i < X.shape[0]) & (j < X.shape[1]); q, i, j = q[ok], i[ok], j[ok]; d = W[i, j] - q[:, 1] * side; g = (d > -OUT) & (d < IN); D = np.full(X.shape, np.inf); np.minimum.at(D, (i[g], j[g]), d[g])
                D = np.minimum(D, cv2.erode(np.where(np.isfinite(D), D, 9).astype(np.float32), np.ones((3, 3), np.uint8)) + np.where(np.isfinite(D), 99, 0))                              # small gaps between the samples
            else:
                t = np.arange(-OUT, IN, .05); Q = np.stack([np.repeat(X[..., None], len(t), 2), (W[..., None] - t) * side, np.repeat(Z[..., None], len(t), 2)], -1); s = np.concatenate([np.asarray(S.sdf(c)).reshape(-1) for c in np.array_split(Q.reshape(-1, 3), 12)]).reshape(Q.shape[:3]); h = s < 0; D = np.where(h.any(2), t[h.argmax(2)], np.inf)
            D = np.where(D > 50, np.inf, D); d = np.where(np.isfinite(D[m]), D[m], IN); line += f" | {100 * np.mean(d < .35):4.0f}% closed, half deeper than {np.median(d):4.2f} m"; v = np.clip(np.where(np.isfinite(D), D, IN) / IN, 0, 1); im = cv2.applyColorMap((255 * v).astype(np.uint8), cv2.COLORMAP_TURBO); im[D < .2] = (90, 90, 90); im = cv2.resize(im[::-1], None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST); p = np.round(np.c_[(P[:, 0] - x0) / STEP, X.shape[0] - (P[:, 1] - z0) / STEP] * 6).astype(np.int32); cv2.polylines(im, [p], True, (255, 255, 255), 2); cv2.putText(im, f"{name}: {n}", (6, 18), 0, .55, (0, 0, 0), 4); cv2.putText(im, f"{name}: {n}", (6, 18), 0, .55, (255, 255, 255), 1); row.append(cv2.copyMakeBorder(im, 3, 3, 3, 3, cv2.BORDER_CONSTANT))
        rows.append(np.hstack(row)); tab.append(line)
    print(" " * 20 + "   " + "   ".join(f"{n:38s}" for n, _ in L)); print("\n".join(tab)); w = max(r.shape[1] for r in rows); im = np.vstack([cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]); f = min(1, 1900 / w); cv2.imwrite(out, cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)); print(out, "grey = closed within 0.2 m, blue = shallow ... red = 3 m deep or more")


if __name__ == "__main__": main()
