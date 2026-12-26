import json, numpy as np, torch
import tools_shipsdf as T
from tools_sil_eval import read_cameras
tf = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
s, R, t = float(tf["s"]), np.array(tf["R"]), np.array(tf["t"])
to_rh = lambda X: s * X @ R.T + t
z = np.load("work-rs-data2/usermodel/prior_12cl_m15.npz"); G = z["grid"].astype(np.float32); org = z["org"]; st = float(z["step"]); n = np.array(G.shape)
def prior_at(P):
    i = np.round((P - org) / st).astype(int)
    ok = ((i >= 0) & (i < n)).all(1)
    v = np.full(len(P), np.inf); v[ok] = G[i[ok, 0], i[ok, 1], i[ok, 2]]
    return v
cams = read_cameras("work-rs-data2/control-mesh-ba12")
C = np.array([-c["R"].T @ c["t"] for c in cams]); names = [c["name"] for c in cams]
onb = (C[:, 0] > -2) & (C[:, 0] < 104) & (np.abs(C[:, 1]) < 13) & (C[:, 2] > 4.6) & (C[:, 2] < 40)
pv = prior_at(C)
print("on-board cameras (BA box): name, Rhino xyz, prior sdf")
for i in np.flatnonzero(onb)[np.argsort(C[onb, 0])]:
    Xr = to_rh(C[i]); print(f"  {names[i][:44]:44s} {Xr[0]:6.1f} {Xr[1]:6.1f} {Xr[2]:5.2f}  prior {pv[i]:+.2f}{'  INSIDE' if pv[i] <= 0.3 else ''}")
tP, tsig, op, oc = T.load_ties("work-rs-data2/control-mesh-ba12", names, [0, -13, 4.6], [104, 13, 40])
nsc = np.zeros(len(tP), int)
scene = np.array([nm.rsplit("_", 1)[0] for nm in names])
import collections
sc = collections.defaultdict(set)
for p_, c_ in zip(op, oc): sc[p_].add(scene[c_])
nsc = np.array([len(sc[i]) for i in range(len(tP))])
Tr = to_rh(np.asarray(tP))
regions = {"aft deck 7.85": (4.5, 30, 0, 8, 7.85), "13.35 exposed": (31, 37.5, 0, 7.5, 13.35), "16.1 exposed": (38, 45, 0, 7.5, 16.1),
           "18.75 aft of wheelhouse": (45.5, 47, 0, 7.5, 18.75), "18.75 front": (65, 68.5, 0, 7, 18.75), "18.75 wings": (47, 64.7, 7.6, 9.5, 18.75),
           "compass deck": (47.5, 64.5, 0, 7, 22.92), "forecastle aft of heli": (69.5, 77, 0, 7.5, 17.1)}
for k, (x0, x1, y0, y1, h) in regions.items():
    m = (Tr[:, 0] > x0) & (Tr[:, 0] < x1) & (np.abs(Tr[:, 1]) >= y0) & (np.abs(Tr[:, 1]) < y1) & (Tr[:, 2] > h - 1) & (Tr[:, 2] < h + 2.5) & (np.asarray(tsig) <= 0.15)
    zz = Tr[m, 2] - h
    hist = np.histogram(zz, bins=np.arange(-1.0, 2.51, 0.25))[0]
    print(f"{k:24s} {m.sum():5d} ties (sigma<=15cm; {int((m & (nsc >= 2)).sum())} multi-scene), z - {h} per 0.25 m from -1.0: {' '.join(f'{v:3d}' for v in hist)}")
