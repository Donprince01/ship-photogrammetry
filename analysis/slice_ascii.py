"""ASCII y-z section of an OBJ mesh at given x (CPU). usage: slice_ascii.py mesh.obj[:yup] side x1,x2 [ymin ymax zmin zmax]"""
import sys, numpy as np
sys.path.insert(0, "."); import tools_sil_eval as E
p = sys.argv[1]; yup = p.endswith(":yup"); p = p[:-4] if yup else p
side = float(sys.argv[2]); xs = [float(v) for v in sys.argv[3].split(",")]
y0, y1, z0, z1 = [float(v) for v in sys.argv[4:8]] if len(sys.argv) > 7 else (3.0, 9.8, 12.0, 17.6)
V, F = E.read_obj(p, yup=yup); V = np.asarray(V, np.float64); F = np.asarray(F)
for x in xs:
    T = V[F]; s = T[:, :, 0] - x; cross = (s.min(1) < 0) & (s.max(1) > 0); T = T[cross]; s = s[cross]
    pts = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        m = (s[:, a] < 0) != (s[:, b] < 0); w = s[m, a] / (s[m, a] - s[m, b])
        pts.append(T[m, a] + w[:, None] * (T[m, b] - T[m, a]))
    P = np.vstack(pts); P = P[(side * P[:, 1] > y0) & (side * P[:, 1] < y1) & (P[:, 2] > z0) & (P[:, 2] < z1)]
    ny, nz = int(round((y1 - y0) / 0.1)), int(round((z1 - z0) / 0.2))
    G = np.full((nz, ny), "."); iy = ((side * P[:, 1] - y0) / 0.1).astype(int); iz = ((z1 - P[:, 2]) / 0.2).astype(int)
    G[np.clip(iz, 0, nz - 1), np.clip(iy, 0, ny - 1)] = "#"
    print(f"x {x}  surface crossings (y {side * y0:.1f} .. {side * y1:.1f} left to right, 0.1 m; z {z1} top .. {z0}, 0.2 m)")
    for k in range(nz): print(f"  z {z1 - k * 0.2 - 0.1:5.1f} " + "".join(G[k]))
