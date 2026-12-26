"""Forecastle deck vs helideck: user's model faces near 16 m, tie heights relative to the helideck plane, on-deck cameras."""
import sys, json, collections, numpy as np
from pathlib import Path
sys.path.insert(0, "work-rs-data2/usermodel")
import tools_shipsdf as T
from tools_sil_eval import read_cameras
from um_load import load

tf = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
s, R, t = float(tf["s"]), np.array(tf["R"]), np.array(tf["t"])
to_rh = lambda X: s * X @ R.T + t
to_ba = lambda X: ((X - t) / s) @ R

# ---- user's model: horizontal faces 15.5-17.5 m, x > 60 m (Rhino)
V, F, G, names = load()
a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
cr = np.cross(b - a, c - a); area = np.linalg.norm(cr, axis=1) / 2 / 1e6
nz = cr[:, 2] / (np.linalg.norm(cr, axis=1) + 1e-12)
cz = (a[:, 2] + b[:, 2] + c[:, 2]) / 3; cx = (a[:, 0] + b[:, 0] + c[:, 0]) / 3
sel = (np.abs(nz) > 0.995) & (cz > 15500) & (cz < 17500) & (cx > 60000)
print("user's model, horizontal faces 15.5-17.5 m at Rhino x > 60 m:")
lev = collections.defaultdict(list)
for i in np.flatnonzero(sel):
    lev[round(cz[i] / 10) * 10].append(i)
for z_, ii in sorted(lev.items()):
    P = np.concatenate([a[ii], b[ii], c[ii]])
    print(f"  z {z_ / 1000:6.2f} m: {area[ii].sum():6.1f} m2, x {P[:, 0].min() / 1000:5.1f}..{P[:, 0].max() / 1000:5.1f}, "
          f"y {P[:, 1].min() / 1000:5.1f}..{P[:, 1].max() / 1000:5.1f}  layers {sorted(set(names[G[k]].split('|')[0] for k in ii))}")

# ---- helideck plane from its control points (BA)
pts = T.read_ba_points(Path("work-rs-data2/control-mesh-ba12"))
H = np.array([pts[f"point {i}"] for i in [2, 23, 44, 45, 46, 47, 48, 49, 50, 51, 52] if f"point {i}" in pts])
m0 = H.mean(0); _, _, Vt = np.linalg.svd(H - m0); nn = Vt[-1] * np.sign(Vt[-1][2])
plane = lambda P: (P - m0) @ nn                      # metres above the helideck plane
print(f"helideck plane from {len(H)} control points: rms {np.sqrt(np.mean(plane(H) ** 2)) * 100:.1f} cm")
for nm, p in sorted(pts.items(), key=lambda kv: int(kv[0].split()[-1])):
    pr = to_rh(p)
    if pr[0] > 62 and pr[2] > 15:
        print(f"  {nm:10s} Rhino {pr[0]:6.2f} {pr[1]:6.2f} {pr[2]:6.2f}   above helideck plane {plane(p) * 100:+6.1f} cm")

# ---- ties
cams = read_cameras("work-rs-data2/control-mesh-ba12")
cn = [c_["name"] for c_ in cams]
tP, tsig, op, oc = T.load_ties("work-rs-data2/control-mesh-ba12", cn, [0, -13, 4.6], [104, 13, 40])
tP = np.asarray(tP); tsig = np.asarray(tsig)
scene = np.array([nm.rsplit("_", 1)[0] for nm in cn])
sc = collections.defaultdict(set)
for p_, c_ in zip(op, oc): sc[p_].add(scene[c_])
nsc = np.array([len(sc[i]) for i in range(len(tP))])
Tr = to_rh(tP); dh = plane(tP)
REG = {"helideck x78-96 |y|<6.8": (78, 96, 0, 6.8), "behind heli x69.5-76.4 |y|<7.5": (69.5, 76.4, 0, 7.5),
       "beside heli x78-95 |y|7.0-8.3": (78, 95, 7.0, 8.3), "heli edge band x76.4-78 |y|<7.5": (76.4, 78, 0, 7.5)}
bins = np.arange(-0.6, 0.61, 0.05)
print("\ntie heights above the helideck plane (sigma <= 15 cm), 5 cm bins from -0.60:")
print(" " * 34 + " ".join(f"{v:+.2f}"[1:] if v >= 0 else f"{v:.2f}"[1:] for v in bins[:-1]))
for k, (x0, x1, y0, y1) in REG.items():
    for ms in (1, 2):
        mk = (Tr[:, 0] > x0) & (Tr[:, 0] < x1) & (np.abs(Tr[:, 1]) >= y0) & (np.abs(Tr[:, 1]) < y1) & (tsig <= 0.15) & (nsc >= ms) & (np.abs(dh) < 0.6)
        h = np.histogram(dh[mk], bins=bins)[0]
        print(f"{k[:27]:27s} sc>={ms} {' '.join(f'{v:4d}' for v in h)}   n {mk.sum()}, median {np.median(dh[mk]) * 100 if mk.any() else np.nan:+.0f} cm")

# ---- cameras near the forecastle (Rhino x > 66), height above the helideck plane
C = np.array([-c_["R"].T @ c_["t"] for c_ in cams]); Cr = to_rh(C)
mk = (Cr[:, 0] > 66) & (Cr[:, 0] < 100) & (np.abs(Cr[:, 1]) < 9) & (plane(C) > -1) & (plane(C) < 3)
print("\ncameras over the forecastle / helideck (Rhino x > 66): name, Rhino xyz, above helideck plane")
for i in np.flatnonzero(mk)[np.argsort(Cr[mk, 0])]:
    print(f"  {cn[i][:40]:40s} {Cr[i, 0]:6.1f} {Cr[i, 1]:6.1f} {Cr[i, 2]:6.2f}  {plane(C[i]):+.2f} m")
