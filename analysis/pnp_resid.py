"""Per-point residuals of PnP at a fixed focal (mm-eq), plain and RANSAC; overlay image. usage: pnp_resid.py photo f_eq out.jpg"""
import sys, csv, ntpath, numpy as np, cv2
from tools_sil_eval import read_cameras
ba = "work-rs-data2/control-mesh-ba12"
n, feq, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
c = next(c for c in read_cameras(ba) if c["name"] == n)
pts = {r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open(f"{ba}/ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
pts.update({r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open("work-rs-data2/shipsdf/cp_overrides_20261219b.csv", encoding="utf-8"))})
cl = {}
for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8")):
    if len(r) >= 4 and ntpath.basename(r[0]) == n and r[1] in pts: cl[r[1]] = (float(r[2]), float(r[3]))
ks = sorted(cl, key=lambda k: int(k.split()[1])); X = np.array([pts[k] for k in ks]); u = np.array([cl[k] for k in ks])
L = max(c["w"], c["h"]); fx = feq / 36 * L
K = np.array([[fx, 0, c["cx"]], [0, fx, c["cy"]], [0, 0, 1.0]])
ok, rv, tv, inl = cv2.solvePnPRansac(X, u, K, None, reprojectionError=12.0, iterationsCount=2000, flags=cv2.SOLVEPNP_SQPNP)
inl = set(inl[:, 0].tolist()) if inl is not None else set()
ok, rv, tv = cv2.solvePnP(X[sorted(inl)], u[sorted(inl)], K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
pr = cv2.projectPoints(X, rv, tv, K, None)[0][:, 0]
R = cv2.Rodrigues(rv)[0]; C = -R.T @ tv[:, 0]
e = np.linalg.norm(pr - u, axis=1)
print(f"{n} at {feq} mm-eq: inliers {len(inl)}/{len(ks)}, inlier rms {np.sqrt((e[sorted(inl)] ** 2).mean()):.1f} px, camera {np.round(C, 1)}")
for i, k in enumerate(ks): print(f"   {k:>9s} click {u[i].round(0)} proj {pr[i].round(0)} err {e[i]:6.1f} {'in' if i in inl else 'OUT'}  xyz {np.round(X[i], 2)}")
im = cv2.imdecode(np.fromfile(f"{ba}/dense/images/{n}", np.uint8), cv2.IMREAD_COLOR)
for i, k in enumerate(ks):
    a, b = tuple(u[i].astype(int)), tuple(pr[i].astype(int))
    cv2.circle(im, a, 8, (0, 255, 0), 2); cv2.line(im, a, b, (0, 0, 255), 2); cv2.putText(im, k.split()[1], (a[0] + 10, a[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
s = 1400 / max(im.shape[:2]); cv2.imwrite(out, cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
