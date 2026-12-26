"""Do the cameras of a tools_sym_ba solve carry the symmetry? Free re-triangulation of the automatic outer pairs with them.
usage: sym_cams_test.py sym_ba.npz [sym_ba2.npz ...]"""
import sys, csv, numpy as np
sys.path.insert(0, ".")
from tools_sil_eval import read_cameras
from tools_retri_points import triangulate
base = {c["name"]: c for c in read_cameras("work-rs-data2/control-mesh-ba12")}
rows = list(csv.DictReader(open("work-rs-data2/auto_points/auto_all25.csv", encoding="utf-8")))
P = np.array([[float(r[k]) for k in "xyz"] for r in rows])
sel = np.flatnonzero((np.abs(P[:, 1]) > 7.5) & (P[:, 0] > 30) & (P[:, 0] < 72))
port, stbd = sel[P[sel, 1] > 0], sel[P[sel, 1] < 0]
pairs = []
for i in port:
    k = stbd[(np.abs(P[stbd, 0] - P[i, 0]) < 1.0) & (np.abs(P[stbd, 2] - P[i, 2]) < 0.3) & (np.abs(-P[stbd, 1] - P[i, 1]) < 0.6)]
    if len(k): pairs.append((i, k[np.argmin(np.abs(P[k, 0] - P[i, 0]))]))
pairs = np.array(pairs); ids = sorted(set(pairs.ravel()))
def tri_all(cams):
    out = {}
    for i in ids:
        obs = []
        for ob in rows[i]["obs"].split(";"):
            n, uv = ob.split("@")
            if n in cams: u, v = map(float, uv.split(",")); obs.append((cams[n], u, v))
        out[i] = triangulate(cams, obs, P[i].copy())[0] if len(obs) >= 3 else P[i]
    return out
def show(tag, X):
    d = np.array([(X[i][1] + X[j][1]) * 100 for i, j in pairs]); xm = np.array([(X[i][0] + X[j][0]) / 2 for i, j in pairs])
    s = f"{tag:28s}"
    for a, b in ((30, 40), (40, 50), (50, 60), (60, 72)):
        k = (xm >= a) & (xm < b); s += f"  x {a}-{b}: {np.median(d[k]):+6.1f} cm"
    print(s, flush=True)
show("BA12 cameras", tri_all(base))
for f in sys.argv[1:]:
    Z = np.load(f)
    cams = {}
    for n, R, C, F in zip(Z["names"], Z["R"], Z["C"], Z["F"]):
        c = dict(base[str(n)]); c["R"] = R; c["t"] = -R @ C; c["fx"], c["fy"] = F; cams[str(n)] = c
    show(f.split("/")[-2], tri_all(cams))
