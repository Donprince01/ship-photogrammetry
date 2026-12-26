"""Pose-only refit of video frames left out of the BA: lens (f, k) from the nearest BA12 frames of the same clip,
pose refit from the frame's own clicks (BA12 points fixed, robust). usage: refit_neighbour.py [--write dir] key ..."""
import csv, ntpath, re, sys, shutil, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry/scratch")
import tools_ba_cams as B
args = sys.argv[1:]; out = None
if args[:1] == ["--write"]: out, args = Path(args[1]), args[2:]
X, pose = B.load("work-rs-data2/control-mesh-ba12")
excl = {ntpath.basename(l.strip()).casefold() for l in open("work-rs-data2/cameras_wrong_user.txt", encoding="utf-8-sig") if l.strip()}
rows = list(csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")))
names = {ntpath.basename(l.split(maxsplit=9)[9].strip()).casefold(): l.split(maxsplit=9)[9].strip()
         for l in open("work-rs-data2/control-mesh-ba12/seed/images.txt", encoding="utf-8", errors="replace")
         if len(l.split(maxsplit=9)) == 10 and not l.startswith("#")}
def errs(rv, tv, K, D, Xs, uv):
    pr = cv2.projectPoints(Xs, rv, tv, K, D)[0].reshape(-1, 2)
    return np.linalg.norm(pr - uv, axis=1)
res = []
for key in args:
    clip, num = re.match(r"(.+_s\d{3}_)(\d{4})", key).groups()
    nb = sorted((abs(int(k[len(clip):len(clip) + 4]) - int(num)), k) for k in pose
                if k.startswith(clip) and k not in excl and k != key)[:2]
    lens = [pose[k][2] for _, k in nb]
    w, h = lens[0][0], lens[0][1]; f = float(np.mean([l[2] for l in lens])); k1 = float(np.mean([l[5] for l in lens]))
    cx, cy = lens[0][3] - 0.5, lens[0][4] - 0.5
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]); D = np.array([k1, 0, 0, 0.])
    lab, Xs, uv = [], [], []
    for r in rows:
        if len(r) >= 4 and ntpath.basename(r[0]).casefold() == key and r[1].strip() in X:
            lab.append(r[1].strip()[6:]); Xs.append(X[r[1].strip()]); uv.append([float(r[2]), float(r[3])])
    Xs, uv = np.array(Xs), np.array(uv)
    R0, t0, (_, _, f0, cx0, cy0, k0) = pose[key]
    e0 = errs(cv2.Rodrigues(R0)[0], t0.reshape(3, 1), np.array([[f0, 0, cx0 - .5], [0, f0, cy0 - .5], [0, 0, 1]]), np.array([k0, 0, 0, 0.]), Xs, uv)
    best = None
    for _, nk in [(0, key)] + nb:                       # start from its own pose and from each neighbour's
        Rs, ts = pose[nk][0], pose[nk][1]; rv, tv = cv2.Rodrigues(Rs)[0], ts.reshape(3, 1)
        for _ in range(6):
            e = errs(rv, tv, K, D, Xs, uv); inl = e < max(8.0, 2.5 * np.median(e))
            ok, rv, tv = cv2.solvePnP(Xs[inl], uv[inl], K, D, rv.copy(), tv.copy(), True, cv2.SOLVEPNP_ITERATIVE)
        e = errs(rv, tv, K, D, Xs, uv); s = np.sum(np.minimum(e, 20) ** 2)
        if best is None or s < best[0]: best = (s, rv, tv, e)
    s, rv, tv, e = best; R = cv2.Rodrigues(rv)[0]
    C0, C1 = -R0.T @ t0, (-R.T @ tv).ravel(); Cn = [-pose[k][0].T @ pose[k][1] for _, k in nb]
    print(f"{key}: lens from {[k[len(clip):len(clip)+4] for _, k in nb]} (hfov {np.degrees(2*np.arctan(w/2/f)):.1f}, k {k1:+.3f})")
    print(f"   old camera: median {np.median(e0):4.1f}  max {e0.max():3.0f} px   cam {np.round(C0, 0)}")
    print(f"   refit     : median {np.median(e):4.1f}  max {e.max():3.0f} px   cam {np.round(C1, 0)}   neighbours {[list(np.round(c, 0)) for c in Cn]}")
    print("   worst:", ", ".join(f"{lab[i]} {e[i]:.0f}" for i in np.argsort(-e)[:4]))
    res.append((key, w, h, f, cx + .5, cy + .5, k1, R, tv.ravel(), e, [k for _, k in nb]))
if out:
    (out / "seed").mkdir(parents=True, exist_ok=True)
    shutil.copyfile("work-rs-data2/control-mesh-ba12/ba-points.csv", out / "ba-points.csv")
    def r2q(R):
        q = np.array([1 + R[0, 0] + R[1, 1] + R[2, 2], 1 + R[0, 0] - R[1, 1] - R[2, 2], 1 - R[0, 0] + R[1, 1] - R[2, 2], 1 - R[0, 0] - R[1, 1] + R[2, 2]])
        q = np.sqrt(np.maximum(q, 0)) / 2
        q[1:] *= np.sign([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) + (np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) == 0)
        return q
    with open(out / "seed/cameras.txt", "w", encoding="utf-8") as fc, open(out / "seed/images.txt", "w", encoding="utf-8") as fi, \
         open(out / "refits.csv", "w", encoding="utf-8", newline="") as fr:
        fc.write("# video frames left out of BA12 (cameras_wrong_user.txt): lens from the nearest BA12 frames of the clip, pose refit from own clicks\n")
        fr.write("image,clicks,median_px,max_px,f_px,k,lens_from\n")
        for i, (key, w, h, f, cx, cy, k1, R, t, e, nbk) in enumerate(res, 1):
            fc.write(f"{i} SIMPLE_RADIAL {w} {h} {f} {cx} {cy} {k1}\n")
            q = r2q(R); fi.write(f"{i} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} {i} {names[key]}\n\n")
            fr.write(f"{names[key]},{len(e)},{np.median(e):.1f},{e.max():.1f},{f:.1f},{k1:.4f},{' '.join(names[k] for k in nbk)}\n")
    X2, P2 = B.load(out)                                   # round trip: the written cameras must reproduce the fit
    for key, *_, e, _ in res:
        R_, t_, cam = P2[key]
        lab_e = [np.linalg.norm(B.project(P2[key], X[r[1].strip()]) - np.array([float(r[2]), float(r[3])]))
                 for r in rows if len(r) >= 4 and ntpath.basename(r[0]).casefold() == key and r[1].strip() in X]
        print(f"   written {key}: median {np.median(lab_e):.1f} px (fit {np.median(e):.1f})")
    print("wrote", out)
