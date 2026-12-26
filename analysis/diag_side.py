"""Like-for-like check of the midship asymmetry: the user's hull control points 1 (stbd) / 6 (port) against the automatic
points around them, triangulated from the SAME BA12 cameras, all photos and leave-one-source-out.
usage: diag_side.py auto.csv"""
import csv, re, sys, collections, numpy as np
sys.path.insert(0, ".")
from tools_sil_eval import read_cameras
from step4_anchored_ba import ascii_name

BA = "work-rs-data2/control-mesh-ba12"
pin = {c["name"].casefold(): c for c in read_cameras(BA)}
# SIMPLE_RADIAL seed cameras for the raw click coordinates
scam = {}
for l in open(f"{BA}/seed/cameras.txt", encoding="utf-8"):
    if l.startswith("#") or not l.strip(): continue
    q = l.split(); scam[int(q[0])] = [float(v) for v in q[4:]]
def q2R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
seed = {}
for l in open(f"{BA}/seed/images.txt", encoding="utf-8"):
    if l.startswith("#") or not l.strip(): continue
    q = l.split(maxsplit=9)
    if len(q) < 10: continue
    seed[q[9].strip().casefold()] = (q2R(np.array(q[1:5], float)), np.array(q[5:8], float), scam[int(q[8])])

def src(name):
    m = re.match(r"(.+?)_s\d{3}_\d{4}\.", name)
    return m.group(1) if m else name.rsplit(".", 1)[0]

def ray_pin(name, u, v):
    c = pin[name.casefold()]
    d = np.array([(u - c["cx"]) / c["fx"], (v - c["cy"]) / c["fy"], 1.0])
    C = -c["R"].T @ c["t"]; dw = c["R"].T @ d
    return C, dw / np.linalg.norm(dw), c["fx"]

def ray_click(name, u, v):
    R, t, (f, cx, cy, kk) = seed[name]
    ad, bd = (u - cx) / f, (v - cy) / f; a, b = ad, bd
    for _ in range(20):
        r2 = a * a + b * b; a, b = ad / (1 + kk * r2), bd / (1 + kk * r2)
    dw = R.T @ np.array([a, b, 1.0])
    return -R.T @ t, dw / np.linalg.norm(dw), f

def tri(rays, X0=None, robust=True):
    """rays: list of (C, d, f). Weighted least squares (angular error ~ px / f), Cauchy-like reweighting."""
    w = np.ones(len(rays)); X = X0
    for it in range(12):
        A = np.zeros((3, 3)); b = np.zeros(3)
        for (C, d, f), wi in zip(rays, w):
            dep = 50.0 if X is None else max(np.dot(X - C, d), 1.0)
            M = (np.eye(3) - np.outer(d, d)) * wi * (f / dep) ** 2
            A += M; b += M @ C
        X = np.linalg.solve(A, b)
        e = np.array([np.linalg.norm(np.cross(X - C, d)) / max(np.dot(X - C, d), 1.0) * f for C, d, f in rays])
        if not robust: break
        s = max(1.4826 * np.median(e), 0.7); w = 1 / (1 + (e / (2.5 * s)) ** 2)
    return X, e

def azim_spread(rays):
    az = np.degrees(np.arctan2([d[1] for _, d, _ in rays], [d[0] for _, d, _ in rays]))
    return np.ptp(az)

bp = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{BA}/ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
clicks = collections.defaultdict(list)
for r in csv.reader(open("work-rs-data2/clicks_v12.csv", encoding="utf-8")):
    if len(r) < 4: continue
    name = ascii_name(r[0].replace("\\", "/").rsplit("/", 1)[-1]).casefold()
    if name in seed: clicks[r[1]].append((name, float(r[2]), float(r[3])))

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
def auto_rays(r):
    out = []
    for o in r["obs"].split(";"):
        n, uv = o.split("@"); u, v = map(float, uv.split(","))
        if n.casefold() in pin: out.append((src(n), ray_pin(n, u, v)))
    return out

def report(label, rays_by):
    rays = [ry for _, ry in rays_by]
    X, e = tri(rays)
    srcs = collections.Counter(s for s, _ in rays_by)
    line = f"{label:28s} n {len(rays):3d}  all: |y| {abs(X[1]):6.3f} (x {X[0]:5.1f} z {X[2]:4.1f})  az spread {azim_spread(rays):5.1f} deg"
    print(line)
    for s, k in srcs.most_common(6):
        rest = [ry for ss, ry in rays_by if ss != s]
        if len(rest) < 3 or azim_spread(rest) < 2: print(f"      without {s:28s} ({k:3d}): too few / no angle"); continue
        Xr, _ = tri(rest, X)
        only = [ry for ss, ry in rays_by if ss == s]
        txt = ""
        if len(only) >= 3 and azim_spread(only) >= 3:
            Xo, _ = tri(only, X); txt = f"   only it: |y| {abs(Xo[1]):6.3f} (az {azim_spread(only):4.1f})"
        print(f"      without {s:28s} ({k:3d}): |y| {abs(Xr[1]):6.3f}  shift {(abs(Xr[1]) - abs(X[1])) * 100:+6.1f} cm{txt}")
    return X

for cp, side in (("point 6", "port"), ("point 1", "stbd")):
    print(f"===== {side}: control {cp} (BA {bp[cp].round(3)})")
    cr = [(src(n), ray_click(n, u, v)) for n, u, v in clicks[cp]]
    Xc = report(f"CP {cp.split()[1]} clicks", cr)
    sgn = 1 if side == "port" else -1
    near = [r for r in rows if abs(float(r["x"]) - Xc[0]) < 6 and abs(float(r["z"]) - Xc[2]) < 1.2 and sgn * float(r["y"]) > 8]
    ys = np.array([abs(float(r["y"])) for r in near])
    print(f"  {len(near)} automatic points within 6 m (x) / 1.2 m (z): |y| median {np.median(ys):.3f}  (min {ys.min():.3f} max {ys.max():.3f})")
    # pool all the automatic points' sources
    pool = collections.Counter(s for r in near for s, _ in auto_rays(r))
    print("  their sources:", ", ".join(f"{s} {k}" for s, k in pool.most_common(10)))
    for r in sorted(near, key=lambda r: float(r["x"]))[:8]:
        report(f"{r['point']} x{float(r['x']):5.1f} z{float(r['z']):4.1f}", auto_rays(r))
