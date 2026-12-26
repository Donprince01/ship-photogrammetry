"""Refit one photo's camera from its own clicks (BA12 points fixed): pose + focal (+ radial k), robust."""
import csv, ntpath, sys, numpy as np, cv2
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry/scratch")
from ba12h import seed, P, proj
rows = list(csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")))
def fit(key, f, k, rvec, tvec, cx, cy, Xs, uv):
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]); D = np.array([k, 0, 0, 0], float)
    ok, rv, tv = cv2.solvePnP(Xs, uv, K, D, rvec.copy(), tvec.copy(), True, cv2.SOLVEPNP_ITERATIVE)
    pr = cv2.projectPoints(Xs, rv, tv, K, D)[0].reshape(-1, 2)
    return rv, tv, np.linalg.norm(pr - uv, axis=1)
for key in sys.argv[1:]:
    lab, Xs, uv = [], [], []
    for r in rows:
        if len(r) >= 4 and ntpath.basename(r[0]).casefold() == key and r[1].strip() in P:
            lab.append(r[1].strip()[6:]); Xs.append(P[r[1].strip()]); uv.append([float(r[2]), float(r[3])])
    Xs, uv = np.array(Xs, float), np.array(uv, float)
    R, t, (f0, cx, cy, k0) = seed[key]
    rv0 = cv2.Rodrigues(R)[0]; tv0 = t.reshape(3, 1)
    e0 = np.linalg.norm(np.array([proj(key, x) for x in Xs]) - uv, axis=1)
    best = None
    for k in (k0, 0.0):
        for f in f0 * np.exp(np.linspace(-0.4, 0.4, 81)):
            rv, tv, e = fit(key, f, k, rv0, tv0, cx, cy, Xs, uv)
            cost = np.sum(np.minimum(e, 30) ** 2)
            if best is None or cost < best[0]: best = (cost, f, k, rv, tv, e)
    cost, f, k, rv, tv, e = best
    C0 = -R.T @ t; C1 = (-cv2.Rodrigues(rv)[0].T @ tv).ravel()
    print(f"{key}: now median {np.median(e0):.1f} max {e0.max():.0f} px  ->  refit median {np.median(e):.1f} max {e.max():.0f} px "
          f"(f {f0:.0f}->{f:.0f}, k {k0:.3f}->{k:.3f}, camera moved {np.linalg.norm(C1 - C0):.1f} m)")
    print("   worst after refit:", ", ".join(f"{lab[i]} {e[i]:.0f}" for i in np.argsort(-e)[:5]))
