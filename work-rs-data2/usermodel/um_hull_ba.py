"""User's hull mesh (no pods / propeller) moved into the BA12 frame (inverse of ba12_to_rhino) and clipped at the same
waterline cut as the ShipSDF meshes (BA z >= 4.6), so its hull lines start where ours do."""
import sys, json, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "work-rs-data2/usermodel")
from tools_sil_eval import read_obj
T = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
s, R, t = T["s"], np.array(T["R"]), np.array(T["t"])
V, F = read_obj("work-rs-data2/usermodel/usermodel_hull_m.obj", False)           # Rhino frame, metres
Vb = ((V - t) / s) @ R                                                            # X_r = s R X_b + t  ->  X_b = R^T (X_r - t) / s
zc = float(sys.argv[1]) if len(sys.argv) > 1 else 4.6
d = Vb[F][:, :, 2] - zc
up = d >= 0
n = up.sum(1)
keep = F[n == 3]
out_v = [Vb]; out_f = [keep]; nv = len(Vb)
def edge_pt(a, b, da, db):
    return a + (b - a) * (da / (da - db))[:, None]
for cnt in (1, 2):
    sel = np.flatnonzero(n == cnt)
    if not len(sel):
        continue
    odd = up[sel] if cnt == 1 else ~up[sel]                                       # the vertex on its own side
    k = np.argmax(odd, 1)
    i0 = F[sel, k]; i1 = F[sel, (k + 1) % 3]; i2 = F[sel, (k + 2) % 3]
    d0 = d[sel, k]; d1 = d[sel, (k + 1) % 3]; d2 = d[sel, (k + 2) % 3]
    p01 = edge_pt(Vb[i0], Vb[i1], d0, d1); p02 = edge_pt(Vb[i0], Vb[i2], d0, d2)
    m = len(sel)
    a = nv + np.arange(m); b = nv + m + np.arange(m)
    out_v += [p01, p02]; nv += 2 * m
    if cnt == 1:                     # only vertex 0 above: triangle (0, p01, p02)
        out_f.append(np.c_[i0, a, b])
    else:                            # vertex 0 below: quad (p01, 1, 2, p02)
        out_f.append(np.c_[a, i1, i2]); out_f.append(np.c_[a, i2, b])
Vo = np.vstack(out_v); Fo = np.vstack(out_f)
used = np.unique(Fo); remap = np.full(len(Vo), -1, np.int64); remap[used] = np.arange(len(used))
with open("work-rs-data2/usermodel/usermodel_hull_ba_cut.obj", "w") as f:
    np.savetxt(f, Vo[used], fmt="v %.5f %.5f %.5f")
    np.savetxt(f, remap[Fo] + 1, fmt="f %d %d %d")
print(f"clipped at BA z {zc}: {len(Fo)} faces kept of {len(F)}; BA z range {Vo[used][:, 2].min():.3f}..{Vo[used][:, 2].max():.3f}")
