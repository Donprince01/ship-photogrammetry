"""which cameras fit the big crane best: every matched detail on the crane (ship-points p7) is placed from the photos both camera sets share, then the misses in cm at the crane"""
import sys, json, numpy as np; sys.path[:0] = ["analysis", "."]
from pathlib import Path
import tools_ship_points as SP
D = Path("work-rs-data2/objects/dreggen"); C = SP.cameras(); names = [c["name"] for c in C]; z = np.load("work-rs-data2/ship-points/p7/points.npz"); X, op, oc, uv = z["X"], z["op"], z["oc"], z["ouv"].astype(float); b = np.array([18.2, 35.25, -9.1, -5.6, 7.48, 15.3]).reshape(3, 2); k = ((X > b[:, 0]) & (X < b[:, 1])).all(1); k = k[op]; op, oc, uv = op[k], oc[k], uv[k]
sets = {"ship's cameras": None, "align_p": "align_p.json", "crane's own (align4s)": "align4s.json"}; J = {n: (json.load(open(D / f))["cams"] if f else None) for n, f in sets.items()}; common = [all(j is None or n in j for j in J.values()) for n in names]; k = np.array(common)[oc]; op, oc, uv = op[k], oc[k], uv[k]
for it in range(2): n = np.bincount(op, minlength=len(X)); k = n[op] >= 4; op, oc, uv = op[k], oc[k], uv[k]
u, op = np.unique(op, return_inverse=True); print(f"{sum(common)} photos, {len(u)} details, {len(op)} sightings"); rng = np.random.default_rng(0); test = rng.random(len(op)) < .2
for nm, j in J.items():
    R = np.stack([np.array(j[n]["R"]) if j and n in j else C[i]["R"] for i, n in enumerate(names)]); Ce = np.stack([np.array(j[n]["C"]) if j and n in j else -C[i]["R"].T @ C[i]["t"] for i, n in enumerate(names)]); f = np.array([[c["fx"], c["fy"]] for c in C]) * np.array([j[n]["zoom"] if j and n in j else 1. for n in names])[:, None]; cc = np.array([[c["cx"], c["cy"]] for c in C])
    d = np.concatenate([(uv - cc[oc]) / f[oc], np.ones((len(op), 1))], 1); d = np.einsum("nji,nj->ni", R[oc], d); d /= np.linalg.norm(d, axis=1, keepdims=True); w = np.where(test, 0., 1.); P = None
    for it in range(12):
        A = np.eye(3) - d[:, :, None] * d[:, None]; M = np.zeros((len(u), 3, 3)); v = np.zeros((len(u), 3)); np.add.at(M, op, w[:, None, None] * A); np.add.at(v, op, w[:, None] * np.einsum("nij,nj->ni", A, Ce[oc])); P = np.linalg.solve(M + 1e-6 * np.eye(3), v[..., None])[..., 0]; e = np.linalg.norm(np.einsum("nij,nj->ni", A, P[op] - Ce[oc]), axis=1); w = np.where(test, 0., 1 / (1 + (e / .05) ** 2))
    q = np.round(np.percentile(e[test], [25, 50, 75, 90]) * 100, 1); pp = np.array([np.median(e[test & (oc == i)]) for i in np.unique(oc) if (test & (oc == i)).sum() > 5]) * 100; print(f"{nm:24s} held-back sightings miss by {q} cm (25/50/75/90 %); per photo median 50/90 %: {np.round(np.percentile(pp, [50, 90]), 1)}")
