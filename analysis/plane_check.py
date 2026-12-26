"""How flat and square are a mesh's surfaces where the user's model has a flat face nearby (the --axes grid)?
usage: plane_check.py <axes.npz> <mesh.obj (BA frame)> [more meshes]"""
import sys, numpy as np
from tools_sil_eval import read_obj
z = np.load(sys.argv[1]); lab, org, st, dirs = z["lab"], z["org"], float(z["step"]), z["dirs"]
horiz = np.abs(dirs[:, 2]) > np.cos(np.radians(2.0))
for path in sys.argv[2:]:
    V, F = read_obj(path, False); V = np.asarray(V, np.float64); F = np.asarray(F)
    T = V[F]; c = T.mean(1); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1)
    ok = a > 1e-12; T, c, n, a = T[ok], c[ok], n[ok] / a[ok, None], a[ok] / 2
    i = np.round((c - org) / st).astype(int)
    inb = np.all((i >= 0) & (i < np.array(lab.shape)), 1)
    L = np.full(len(c), -1); L[inb] = lab[i[inb, 0], i[inb, 1], i[inb, 2]]
    m = L >= 0
    ang = np.degrees(np.arccos(np.clip(np.abs((n[m] * dirs[L[m]]).sum(1)), 0, 1)))
    w = a[m]; hz = horiz[L[m]]
    out = [path.replace("\\", "/").split("/")[-2]]
    for nm, sel in (("decks", hz), ("walls", ~hz)):
        s_ = sel & (ang < 30)                       # the faces the term acts on (within the cone's outer edge)
        if s_.sum() == 0:
            continue
        aw, ww = ang[s_], w[s_]
        o_ = np.argsort(aw); cw = np.cumsum(ww[o_]) / ww.sum()
        med = aw[o_][np.searchsorted(cw, 0.5)]; p90 = aw[o_][np.searchsorted(cw, 0.9)]
        out.append(f"{nm}: {ww.sum():6.0f} m2 within 30 deg, median {med:4.1f} deg, p90 {p90:4.1f}, within 5 deg {ww[aw < 5].sum() / ww.sum() * 100:3.0f} %")
    print(" | ".join(out))
