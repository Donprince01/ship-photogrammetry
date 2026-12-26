"""Robust refit of single photo cameras from their own clicks, BA12 points fixed (2026-12-19).
usage: refit_cams.py [--write <dir>] key key ...   (pose + focal + radial k; truncated-quadratic score)"""
import csv, ntpath, sys, numpy as np, cv2
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry/scratch")
import tools_ba_cams as B
from ba12h import X as X12
args = sys.argv[1:]; out = None
if args[:1] == ["--write"]: out, args = args[1], args[2:]
P = dict(X12)                       # same points as the overlays' BA (BA12)
_, pose12 = B.load("work-rs-data2/control-mesh-ba12"); _, poseG = B.load("work-rs-data2/guess-cams-ba12")
rows = list(csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")))
TR = 25.0
def score(e): return float(np.sum(np.minimum(e, TR) ** 2))
def errs(rv, tv, K, D, Xs, uv):
    pr = cv2.projectPoints(Xs, rv, tv, K, D)[0].reshape(-1, 2)
    z = (cv2.Rodrigues(rv)[0] @ Xs.T + tv.reshape(3, 1))[2]
    e = np.linalg.norm(pr - uv, axis=1); e[z <= 0.5] = 1e4
    return e
def refine(rv, tv, K, D, Xs, uv):
    for _ in range(6):
        e = errs(rv, tv, K, D, Xs, uv)
        inl = e < max(8.0, 2.5 * np.median(e))
        if inl.sum() < 6: break
        ok, rv, tv = cv2.solvePnP(Xs[inl], uv[inl], K, D, rv.copy(), tv.copy(), True, cv2.SOLVEPNP_ITERATIVE)
    return rv, tv, errs(rv, tv, K, D, Xs, uv)
res = []
for key in args:
    lab, Xs, uv = [], [], []
    for r in rows:
        if len(r) >= 4 and ntpath.basename(r[0]).casefold() == key and r[1].strip() in P:
            lab.append(r[1].strip()[6:]); Xs.append(P[r[1].strip()]); uv.append([float(r[2]), float(r[3])])
    Xs, uv = np.array(Xs, float), np.array(uv, float)
    pose = pose12.get(key) or poseG.get(key)
    R0, t0, (w, h, f0, cx0, cy0, k0) = pose
    cx, cy = cx0 - 0.5, cy0 - 0.5                       # B.project convention: u = f a r + cx - 0.5
    K0 = np.array([[f0, 0, cx], [0, f0, cy], [0, 0, 1.0]])
    e0 = errs(cv2.Rodrigues(R0)[0], t0.reshape(3, 1), K0, np.array([k0, 0, 0, 0.]), Xs, uv)
    best = (score(e0), f0, k0, cv2.Rodrigues(R0)[0], t0.reshape(3, 1), e0)
    hf = np.degrees(2 * np.arctan(w / 2 / f0))
    for f in (w / 2) / np.tan(np.radians(np.geomspace(8, 70, 90)) / 2):
        for k in (0.0, -0.1, 0.1, -0.2, 0.2, -0.3, 0.3, -0.45, 0.45):
            K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]); D = np.array([k, 0, 0, 0.])
            inits = [(cv2.Rodrigues(R0)[0], t0.reshape(3, 1))]
            ok, rv, tv, inl = cv2.solvePnPRansac(Xs, uv, K, D, reprojectionError=12.0, iterationsCount=150, flags=cv2.SOLVEPNP_SQPNP)
            if ok: inits.append((rv, tv))
            for rv, tv in inits:
                rv, tv, e = refine(rv, tv, K, D, Xs, uv)
                if score(e) < best[0]: best = (score(e), f, k, rv, tv, e)
    s, f, k, rv, tv, e = best
    R = cv2.Rodrigues(rv)[0]; C0 = -R0.T @ t0; C1 = (-R.T @ tv).ravel()
    print(f"{key} ({len(e)} clicks)\n   now   : median {np.median(e0):5.1f}  max {e0.max():6.0f} px  score {score(e0):7.0f}  hfov {hf:4.1f}  cam {np.round(C0, 1)}")
    print(f"   refit : median {np.median(e):5.1f}  max {e.max():6.0f} px  score {s:7.0f}  hfov {np.degrees(2 * np.arctan(w / 2 / f)):4.1f}  k {k:+.2f}  cam {np.round(C1, 1)} (moved {np.linalg.norm(C1 - C0):.1f} m)")
    print("   worst :", ", ".join(f"{lab[i]} {e[i]:.0f}" for i in np.argsort(-e)[:5]))
    res.append((key, w, h, f, cx + 0.5, cy + 0.5, k, R, tv.ravel(), e, pose12.get(key) is not None))
if out:
    from pathlib import Path
    import shutil
    o = Path(out); (o / "seed").mkdir(parents=True, exist_ok=True)
    shutil.copyfile("work-rs-data2/control-mesh-ba12/ba-points.csv", o / "ba-points.csv")
    def r2q(R):
        w_ = np.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
        x = np.copysign(np.sqrt(max(0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
        y = np.copysign(np.sqrt(max(0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
        z = np.copysign(np.sqrt(max(0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
        return w_, x, y, z
    names = {ntpath.basename(l.split(maxsplit=9)[9].strip()).casefold(): l.split(maxsplit=9)[9].strip()
             for d in ("control-mesh-ba12", "guess-cams-ba12") for l in open(f"work-rs-data2/{d}/seed/images.txt", encoding="utf-8", errors="replace")
             if len(l.split(maxsplit=9)) == 10 and not l.startswith("#")}
    with open(o / "seed/cameras.txt", "w", encoding="utf-8") as fc, open(o / "seed/images.txt", "w", encoding="utf-8") as fi, \
         open(o / "refits.csv", "w", encoding="utf-8", newline="") as fr:
        fc.write("# refitted from the photo's own clicks, BA12 points fixed (refit_cams, 2026-12-19)\n")
        fr.write("image,clicks,median_px,max_px,f_px,k,from\n")
        for i, (key, w, h, f, cx, cy, k, R, t, e, inba) in enumerate(res, 1):
            fc.write(f"{i} SIMPLE_RADIAL {w} {h} {f} {cx} {cy} {k}\n")
            q = r2q(R); fi.write(f"{i} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} {i} {names.get(key, key)}\n\n")
            fr.write(f"{names.get(key, key)},{len(e)},{np.median(e):.1f},{e.max():.1f},{f:.1f},{k},{'BA12 (excluded)' if inba else 'guess-cams-ba12'}\n")
    print("wrote", o)
