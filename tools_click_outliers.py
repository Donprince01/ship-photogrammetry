"""Flag control-point clicks that disagree with the other photos.

    python tools_click_outliers.py <colmap seed dir> <cp.csv> <out dir> [limit_px=15]

Uses the cameras of a step4_control_mesh run (COLMAP text seed: cameras.txt, images.txt).
Each point is triangulated robustly from all cameras that clicked it (RANSAC over camera pairs,
then least squares on the inliers). Every click gets its reprojection error, scaled to a
1920 px wide image. Writes:
    click_residuals.csv   image,point,err_px_1920,status   (status ok / outlier / no camera / point unsolved)
    point_summary.csv     point,n_clicks,n_cams,inliers,median_err,x,y,z
    <cp name>_clean.csv   the input clicks without the outliers (clicks on photos without a camera are kept)
The user's click files are only read.
"""
import collections, csv, sys
from pathlib import Path
import numpy as np


def ascii_name(n):
    return n.encode("ascii", "replace").decode("ascii").replace("?", "_")


def qrot(qw, qx, qy, qz):
    return np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                     [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                     [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def read_seed(d):
    cams = {}
    for l in open(d / "cameras.txt", encoding="utf-8"):
        if l.startswith("#") or not l.strip(): continue
        q = l.split()
        cams[int(q[0])] = (q[1], int(q[2]), int(q[3]), [float(v) for v in q[4:]])
    out = {}
    lines = [l.rstrip("\n") for l in open(d / "images.txt", encoding="utf-8") if not l.startswith("#")]
    for l in lines[0::2]:                       # image line, then its POINTS2D line
        q = l.split()
        if len(q) < 10: continue
        R = qrot(*map(float, q[1:5])); t = np.array(list(map(float, q[5:8])))
        model, w, h, p = cams[int(q[8])]
        f, cx, cy = p[0], p[1], p[2]; k = p[3] if model == "SIMPLE_RADIAL" else 0.0
        out[" ".join(q[9:]).lower()] = (R, t, f, cx, cy, k, w, h)
    return out


def project(c, X):
    R, t, f, cx, cy, k, w, h = c
    x = R @ X + t
    if x[2] <= 0: return None
    a, b = x[0] / x[2], x[1] / x[2]; d = 1 + k * (a * a + b * b)
    return np.array([f * d * a + cx, f * d * b + cy])


def undist_ray(c, uv):
    """Normalised (undistorted) image coordinates of a pixel, by fixed-point iteration."""
    R, t, f, cx, cy, k, w, h = c
    a, b = (uv[0] - cx) / f, (uv[1] - cy) / f
    x, y = a, b
    for _ in range(10):
        d = 1 + k * (x * x + y * y); x, y = a / d, b / d
    return x, y


def tri(obs):
    A = []
    for c, uv in obs:
        R, t = c[0], c[1]; P = np.c_[R, t]; x, y = undist_ray(c, uv)
        A += [x * P[2] - P[0], y * P[2] - P[1]]
    _, _, Vt = np.linalg.svd(np.array(A)); X = Vt[-1]
    return X[:3] / X[3] if abs(X[3]) > 1e-12 else None


def err(c, uv, X):
    p = project(c, X)
    return np.inf if p is None else float(np.hypot(*(p - uv)) * 1920 / max(c[6], c[7]))


def solve(obs, limit, rng):
    best, bi = None, []
    n = len(obs)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if len(pairs) > 300: pairs = [pairs[i] for i in rng.choice(len(pairs), 300, replace=False)]
    for i, j in pairs:
        X = tri([obs[i], obs[j]])
        if X is None: continue
        e = np.array([err(c, uv, X) for c, uv in obs])
        inl = np.flatnonzero(e < limit)
        if len(inl) > len(bi): best, bi = X, inl
    if best is None or len(bi) < 2: return None
    for _ in range(3):
        X = tri([obs[i] for i in bi])
        if X is None: break
        e = np.array([err(c, uv, X) for c, uv in obs]); bi2 = np.flatnonzero(e < limit)
        if len(bi2) < 2: break
        best, bi = X, bi2
    return best


def main(seed, cp_csv, out, limit=15):
    seed, cp_csv, out, limit = Path(seed), Path(cp_csv), Path(out), float(limit)
    out.mkdir(parents=True, exist_ok=True)
    cams = read_seed(seed)
    rows = [[v.strip() for v in l.split(",")] for l in open(cp_csv, encoding="utf-8") if l.strip()]
    by_pt = collections.defaultdict(list)
    for k, r in enumerate(rows):
        c = cams.get(ascii_name(Path(r[0]).name).lower())
        if c is not None:
            by_pt[r[1]].append((k, c, np.array([float(r[2]), float(r[3])])))
    rng = np.random.default_rng(0)
    status = ["no camera"] * len(rows); errs = [""] * len(rows); summ = []
    for pt, ob in sorted(by_pt.items(), key=lambda kv: int(kv[0].split()[-1])):
        X = solve([(c, uv) for _, c, uv in ob], limit, rng) if len(ob) >= 2 else None
        if X is None:
            for k, _, _ in ob: status[k] = "point unsolved"
            summ.append((pt, len(ob), "", "", "", "", "", "")); continue
        e = [err(c, uv, X) for _, c, uv in ob]
        for (k, _, _), v in zip(ob, e):
            errs[k] = f"{v:.1f}"; status[k] = "ok" if v < limit else "outlier"
        ok = [v for v in e if v < limit]
        summ.append((pt, len(ob), len({id(c) for _, c, _ in ob}), len(ok), f"{np.median(ok):.1f}", *[f"{v:.3f}" for v in X]))
    with open(out / "click_residuals.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["image", "point", "err_px_1920", "status"])
        for r, e, s in zip(rows, errs, status): w.writerow([r[0], r[1], e, s])
    with open(out / "point_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["point", "n_clicks", "n_cams", "inliers", "median_err", "x", "y", "z"]); w.writerows(summ)
    clean = out / (cp_csv.stem + "_clean.csv")
    clean.write_text("".join(f"{r[0]}, {r[1]}, {r[2]}, {r[3]}\n" for r, s in zip(rows, status) if s != "outlier"), encoding="utf-8")
    print(collections.Counter(status))
    print("wrote", out / "click_residuals.csv", "and", clean)


if __name__ == "__main__":
    main(*sys.argv[1:])
