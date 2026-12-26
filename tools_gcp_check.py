"""Compare control point positions (gcp.csv, metres, Rhino frame) with the points triangulated from a run's cameras.

    python tools_gcp_check.py <run-tag> <gcp.csv> [to_rhino.json]

Triangulates every point from <run-tag>_out/cams + cp_measurements.csv (robust, 4 px at 1920), maps it to
the Rhino frame (to_rhino.json similarity, or a fresh fit to the gcp points when not given) and prints
the 3D difference per point in mm, plus the reprojection error of the gcp position in its clicked images.
"""
import collections, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
import tools_save_analyse as T
import tools_cp_crossref as X_


def fit_sim(A, B):
    ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / (a ** 2).sum()
    return s, R, mb - s * R @ ma


def main(tag, gcp_csv, tr=None):
    out = T.G / f"{tag}_out"
    gcp = {}
    for l in Path(gcp_csv).read_text(encoding="utf-8").splitlines():
        q = l.split(","); gcp[q[0]] = np.array(list(map(float, q[1:4]))) * 1000
    cams = {}
    for x in (out / "cams").rglob("*.xmp"):
        c = X_.read_cam(x)
        if c: cams[(X_.W / x.relative_to(out / "cams")).with_suffix(".jpg").resolve().as_posix().lower()] = c
    clicks = collections.defaultdict(list); size = {}
    for l in (out / "cp_measurements.csv").read_text(encoding="utf-8").splitlines():
        p = [v.strip() for v in l.split(",")]
        if len(p) < 4: continue
        k = Path(p[0]).resolve().as_posix().lower()
        if k in cams:
            if k not in size: size[k] = Image.open(p[0]).size
            clicks[p[1]].append((k, float(p[2]), float(p[3]), cams[k], *size[k], T.Pmat(cams[k], *size[k])))
    tri = {}
    for pt, obs in clicks.items():
        if len(obs) < 2: continue
        X, e = T.robust(obs, tol=4.0)
        sc = np.array([1920 / max(o[4], o[5]) for o in obs])
        tri[pt] = (X, len(obs), float(np.median(e * sc)))
    both = [k for k in gcp if k in tri]
    if tr:
        J = json.load(open(tr)); s, R, t = J["s"], np.array(J["R"]), np.array(J["t"])
    else:
        fit = [k for k in both if tri[k][2] < 5 and tri[k][1] >= 5]      # well-triangulated points only
        for _ in range(3):                                                 # drop the worst third, refit
            s, R, t = fit_sim(np.array([tri[k][0] for k in fit]), np.array([gcp[k] for k in fit]))
            e = {k: np.linalg.norm(s * R @ tri[k][0] + t - gcp[k]) for k in fit}
            fit = [k for k in fit if e[k] <= np.percentile(list(e.values()), 80)]
    print(f"{len(cams)} cameras, {len(tri)} points triangulated, scale {s:.2f} mm/unit")
    rows = []
    for k in both:
        Xr = s * R @ tri[k][0] + t; d = Xr - gcp[k]
        # reprojection of the gcp position into the clicked images (px at 1920)
        Xt = R.T @ (gcp[k] - t) / s
        rp = [np.hypot(*(X_.proj(o[3], X_.K_of(o[3], o[4], o[5]), Xt)[0] - (o[1], o[2]))) * 1920 / max(o[4], o[5]) for o in clicks[k]]
        rows.append((int(k.split()[-1]), np.linalg.norm(d), d, tri[k][1], tri[k][2], np.median(rp)))
    print("point   3D diff mm (dX dY dZ)            imgs  tri px  gcp reproj px")
    for n, dd, d, ni, te, rp in sorted(rows):
        print(f"{n:5d} {dd:7.0f}  ({d[0]:6.0f} {d[1]:6.0f} {d[2]:6.0f})  {ni:5d} {te:6.1f} {rp:8.1f}")
    print("median 3D diff mm", round(float(np.median([r[1] for r in rows]))))
    return {k: (s * R @ tri[k][0] + t, tri[k][1], tri[k][2]) for k in tri}


if __name__ == "__main__":
    main(*sys.argv[1:])
