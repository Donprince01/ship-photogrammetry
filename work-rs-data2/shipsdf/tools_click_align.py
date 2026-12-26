"""Per-photo 2D correction from the user's control-point clicks, in the texture tool's own camera model (BA12 PINHOLE,
on-deck overrides, the run's learned per-photo rotation). Residual = click - projection of the control point.
Model by number of clicks: >= 6 affine, 3-5 similarity, 1-2 translation (all robust, Huber 3 px).
usage: click_align.py <run-dir> [--out align.json] [--show name,...]"""
import csv, json, ntpath, sys, numpy as np
sys.path.insert(0, ".")
from tools_sil_eval import read_cameras

BA = "work-rs-data2/control-mesh-ba12"
a = sys.argv[1:]
def opt(k, d):
    if k in a:
        i = a.index(k); v = a[i + 1]; del a[i:i + 2]; return v
    return d
out = opt("--out", ""); show = opt("--show", "")
run = a[0]
P = {}
for f_ in (f"{BA}/ba-points.csv", "work-rs-data2/shipsdf/cp_overrides_20261219b.csv"):
    for r in csv.DictReader(open(f_, encoding="utf-8")):
        if r.get("x") not in (None, "", "nan"):
            P[r["point"]] = np.array([float(r[k]) for k in "xyz"])
clicks = {}
for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")):
    if len(r) >= 4 and r[1].strip() in P:
        try:
            clicks.setdefault(ntpath.basename(r[0]), []).append((r[1].strip(), float(r[2]), float(r[3])))
        except ValueError:
            pass
corr = {}
for l in list(open(f"{run}/camera_corrections.csv", encoding="utf-8"))[1:]:
    f_ = l.strip().split(","); corr[f_[0]] = np.array([float(v) for v in f_[1:4]]) * 1e-3
ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8"))
cams = {c["name"]: c for c in read_cameras(BA)}
for n, e in ov.items():
    if n in cams:
        cams[n].update(R=np.array(e["R"]), t=np.array(e["t"]), fx=e["fx"], fy=e["fy"], cx=e["cx"], cy=e["cy"])


def project(c, X, w):
    C = -c["R"].T @ c["t"]; d = X - C; dist = np.linalg.norm(d, axis=1); dn = d / dist[:, None]
    dc = dn - np.cross(np.broadcast_to(w, dn.shape), dn)
    q = dc @ c["R"].T
    return np.c_[c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]], q[:, 2], dist


def fit(uv, r, W, H, kind):
    """robust fit of residual r (n,2) as a function of image position uv; returns 2x3 matrix on normalised coords"""
    x = np.c_[(uv[:, 0] - W / 2) / W, (uv[:, 1] - H / 2) / W, np.ones(len(uv))]
    w = np.ones(len(r))
    M = np.zeros((2, 3))
    for _ in range(10):
        if kind == "translation":
            M = np.zeros((2, 3)); M[:, 2] = (w[:, None] * r).sum(0) / w.sum()
        elif kind == "similarity":            # du = a*xn - b*yn + tx, dv = b*xn + a*yn + ty
            A = np.zeros((2 * len(r), 4)); y = r.reshape(-1)
            A[0::2] = np.c_[x[:, 0], -x[:, 1], np.ones(len(r)), np.zeros(len(r))]
            A[1::2] = np.c_[x[:, 1], x[:, 0], np.zeros(len(r)), np.ones(len(r))]
            ww = np.repeat(w, 2)
            p = np.linalg.lstsq(A * ww[:, None] ** 0.5, y * ww ** 0.5, rcond=None)[0]
            M = np.array([[p[0], -p[1], p[2]], [p[1], p[0], p[3]]])
        else:
            for k in range(2):
                M[k] = np.linalg.lstsq(x * w[:, None] ** 0.5, r[:, k] * w ** 0.5, rcond=None)[0]
        e = np.linalg.norm(r - x @ M.T, axis=1)
        w = np.where(e < 3.0, 1.0, 3.0 / np.maximum(e, 1e-9))
    return M, np.linalg.norm(r - x @ M.T, axis=1)


res = {}
rows = []
for name, cl in clicks.items():
    if name not in cams:
        continue
    c = cams[name]
    X = np.array([P[k] for k, _, _ in cl]); uvc = np.array([(u, v) for _, u, v in cl])
    uvp, z, dist = project(c, X, corr.get(name, np.zeros(3)))
    ok = (z > 0.3) & (uvp[:, 0] > -50) & (uvp[:, 0] < c["w"] + 50) & (uvp[:, 1] > -50) & (uvp[:, 1] < c["h"] + 50)
    if ok.sum() == 0:
        continue
    uvp, uvc, dist = uvp[ok], uvc[ok], dist[ok]
    r = uvc - uvp
    n = len(r)
    kind = "affine" if n >= 6 else ("similarity" if n >= 3 else "translation")
    M, e_after = fit(uvp, r, c["w"], c["h"], kind)
    e_before = np.linalg.norm(r, axis=1)
    cm = lambda e: float(np.median(e) * np.median(dist) / c["fx"] * 100)
    res[name] = dict(kind=kind, n=n, M=M.round(3).tolist(), W=c["w"], H=c["h"], med_before_px=round(float(np.median(e_before)), 2),
                     med_after_px=round(float(np.median(e_after)), 2), cm_before=round(cm(e_before), 1), cm_after=round(cm(e_after), 1),
                     dist_m=round(float(np.median(dist)), 1))
    rows.append((name, n, kind, np.median(e_before), np.median(e_after), cm(e_before), cm(e_after), np.median(dist)))
rows.sort(key=lambda t: -t[5])
b = np.array([t[5] for t in rows]); af = np.array([t[6] for t in rows])
print(f"{len(rows)} photos with clicks: cm at the object before p50/p90 {np.median(b):.1f}/{np.percentile(b, 90):.1f}, "
      f"after {np.median(af):.1f}/{np.percentile(af, 90):.1f}")
print("px before p50/p90 %.1f/%.1f after %.1f/%.1f" % (np.median([t[3] for t in rows]), np.percentile([t[3] for t in rows], 90),
                                                       np.median([t[4] for t in rows]), np.percentile([t[4] for t in rows], 90)))
for t in rows[:25]:
    print(f"  {t[0][:48]:48s} n {t[1]:3d} {t[2]:11s} px {t[3]:5.1f} -> {t[4]:5.1f}   cm {t[5]:5.1f} -> {t[6]:5.1f}   at {t[7]:6.1f} m")
for nm in [s for s in show.split(",") if s]:
    for k, v in res.items():
        if k.casefold().startswith(nm.casefold()):
            print(" ", k[:48], v)
if out:
    json.dump(res, open(out, "w"), indent=0)
    print("wrote", out)
