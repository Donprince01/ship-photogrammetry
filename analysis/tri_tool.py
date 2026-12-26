"""Measure 3D points from my own pixel picks in BA12 photos (on-deck overrides applied).
  grid  <out.jpg> <photo> u0,v0,u1,v1 [--zoom 3] [--step 20] [--pts name=x,y,z;...]
        crop of the undistorted photo with a labelled pixel grid (full-image pixel coordinates) + projected 3D points
  tri   <name> <photo>=u,v <photo>=u,v [...]       triangulate one feature, print xyz + residual px per view
  proj  <photo> name=x,y,z;...                     pixel coordinates of 3D points in a photo"""
import sys, json, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, ".")
from tools_sil_eval import read_cameras

BA = Path("work-rs-data2/control-mesh-ba12")
argv = sys.argv[1:]
def opt(k, d):
    if k in argv:
        i = argv.index(k); v = argv[i + 1]; del argv[i:i + 2]; return v
    return d
ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8"))
cams = {c["name"]: c for c in read_cameras(BA)}
for n, e in ov.items():
    if n in cams:
        cams[n].update(R=np.array(e["R"]), t=np.array(e["t"]), fx=e["fx"], fy=e["fy"], cx=e["cx"], cy=e["cy"])
def cam(nm):
    hits = [k for k in cams if k.casefold().startswith(nm.casefold())]
    if not hits:
        sys.exit("no camera: " + nm)
    return cams[hits[0]]
def pr(c, X):
    q = (c["R"] @ np.atleast_2d(X).T).T + c["t"]
    return np.c_[c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]], q[:, 2]
def parse_pts(s):
    return [(p.split("=")[0], np.array([float(v) for v in p.split("=")[1].split(",")])) for p in s.split(";") if p]

cmd = argv.pop(0)
if cmd == "grid":
    zoom = float(opt("--zoom", 3)); step = int(opt("--step", 20)); pts = parse_pts(opt("--pts", ""))
    out, nm, box = argv[0], argv[1], [int(float(v)) for v in argv[2].split(",")]
    c = cam(nm)
    img = cv2.imread(str(BA / "realityscan/input" / c["name"]))
    u0, v0, u1, v1 = max(box[0], 0), max(box[1], 0), min(box[2], img.shape[1]), min(box[3], img.shape[0])
    crop = cv2.resize(img[v0:v1, u0:u1], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    for u in range((u0 // step + 1) * step, u1, step):
        x = int((u - u0) * zoom); big = u % (step * 5) == 0
        cv2.line(crop, (x, 0), (x, crop.shape[0]), (255, 255, 0) if big else (160, 160, 0), 1)
        if big: cv2.putText(crop, str(u), (x + 2, 12), 0, 0.4, (255, 255, 0), 1)
    for v in range((v0 // step + 1) * step, v1, step):
        y = int((v - v0) * zoom); big = v % (step * 5) == 0
        cv2.line(crop, (0, y), (crop.shape[1], y), (255, 255, 0) if big else (160, 160, 0), 1)
        if big: cv2.putText(crop, str(v), (2, y - 2), 0, 0.4, (255, 255, 0), 1)
    for lab, X in pts:
        q, z = pr(c, X)
        if z[0] > 0:
            a, b = (q[0] - (u0, v0)) * zoom
            cv2.circle(crop, (int(a), int(b)), 7, (0, 0, 255), 2); cv2.putText(crop, lab, (int(a) + 8, int(b) - 6), 0, 0.5, (0, 0, 255), 1)
    cv2.imwrite(out, crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(c["name"], f"{img.shape[1]}x{img.shape[0]}", "crop", u0, v0, u1, v1, "->", out)
elif cmd == "proj":
    c = cam(argv[0])
    for lab, X in parse_pts(argv[1]):
        q, z = pr(c, X); print(f"{lab}: {q[0][0]:.1f},{q[0][1]:.1f}  depth {z[0]:.2f} m")
elif cmd == "tri":
    name = argv[0]
    obs = []
    for a in argv[1:]:
        nm, uv = a.split("="); c = cam(nm); obs.append((c, np.array([float(v) for v in uv.split(",")])))
    A = []
    for c, (u, v) in obs:
        P = np.c_[np.diag([c["fx"], c["fy"], 1.0]) @ np.eye(3), [0, 0, 0]]
        K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
        P = K @ np.c_[c["R"], c["t"]]
        A += [u * P[2] - P[0], v * P[2] - P[1]]
    X = np.linalg.svd(np.array(A))[2][-1]; X = X[:3] / X[3]
    for _ in range(20):                       # Gauss-Newton on pixel error
        J, r = [], []
        for c, uv in obs:
            q, z = pr(c, X); r.append(q[0] - uv)
            e = 1e-4; Jc = []
            for k in range(3):
                d = np.zeros(3); d[k] = e; Jc.append((pr(c, X + d)[0][0] - q[0]) / e)
            J.append(np.array(Jc).T)
        J = np.vstack(J); r = np.concatenate(r)
        X = X - np.linalg.lstsq(J, r, rcond=None)[0]
    res = [float(np.linalg.norm(pr(c, X)[0][0] - uv)) for c, uv in obs]
    print(f"{name}={X[0]:.3f},{X[1]:.3f},{X[2]:.3f}   residual px " + " ".join(f"{c['name'][:18]}:{r:.1f}" for (c, _), r in zip(obs, res)))
elif cmd == "ray":       # ray <photo>=u,v axis=value ...   intersect the pixel ray with planes x=, y= or z=
    nm, uv = argv[0].split("="); c = cam(nm); u, v = map(float, uv.split(","))
    C = -c["R"].T @ c["t"]; d = c["R"].T @ np.array([(u - c["cx"]) / c["fx"], (v - c["cy"]) / c["fy"], 1.0])
    for a in argv[1:]:
        ax, val = a.split("="); k = "xyz".index(ax); s = (float(val) - C[k]) / d[k]; X = C + s * d
        print(f"{c['name'][:24]} ({u:.0f},{v:.0f}) {a}: {X[0]:.3f},{X[1]:.3f},{X[2]:.3f}  range {s*np.linalg.norm(d):.1f} m")
elif cmd == "line":      # line <photo>=u1,v1,u2,v2 ... [--at x=16,x=12,...]   3D line from 2D lines in >=2 photos
    at = opt("--at", "")
    N, D = [], []
    for a in argv:
        nm, s = a.split("="); c = cam(nm); u1, v1, u2, v2 = map(float, s.split(","))
        Ki = lambda u, v: np.array([(u - c["cx"]) / c["fx"], (v - c["cy"]) / c["fy"], 1.0])
        n = c["R"].T @ np.cross(Ki(u1, v1), Ki(u2, v2)); n /= np.linalg.norm(n)
        C = -c["R"].T @ c["t"]; N.append(n); D.append(n @ C)
    N, D = np.array(N), np.array(D)
    w, V = np.linalg.eigh(N.T @ N); d = V[:, 0]
    X0 = np.linalg.lstsq(np.vstack([N, d]), np.r_[D, 0.0], rcond=None)[0]
    print(f"line point {X0.round(3)} dir {d.round(4)}  plane misfit {np.abs(N @ X0 - D).round(3)}")
    for spec in [s for s in at.split(",") if s]:
        ax, val = spec.split("="); k = "xyz".index(ax); s_ = (float(val) - X0[k]) / d[k]; X = X0 + s_ * d
        print(f"  at {spec}: {X[0]:.3f},{X[1]:.3f},{X[2]:.3f}")
elif cmd == "draw":      # draw <out.jpg> <photo,photo,...> --poly "x,y,z;x,y,z;...|x,y,z;..." [--box x0,x1,y0,y1,z0,z1] [--h 420] [--cols 3]
    polys = [[np.array([float(v) for v in p.split(",")]) for p in s.split(";") if p] for s in opt("--poly", "").split("|") if s]
    box = opt("--box", ""); Hh = int(opt("--h", 420)); cols = int(opt("--cols", 3)); pts = parse_pts(opt("--pts", ""))
    out, names = argv[0], argv[1].split(",")
    cols_ = [(0, 0, 255), (0, 255, 0), (255, 0, 255), (0, 200, 255), (255, 128, 0)]
    tiles = []
    for nm in names:
        c = cam(nm); img = cv2.imread(str(BA / "realityscan/input" / c["name"]))
        if box:
            b = np.array([float(v) for v in box.split(",")]); cor = np.array([[x, y, z] for x in b[:2] for y in b[2:4] for z in b[4:]])
            uv, z = pr(c, cor)
            if (z <= 0).any():
                u0, v0, u1, v1 = 0, 0, img.shape[1], img.shape[0]
            else:
                u0, v0 = np.maximum(np.floor(uv.min(0)).astype(int), 0); u1, v1 = np.minimum(np.ceil(uv.max(0)).astype(int), (img.shape[1], img.shape[0]))
        else:
            u0, v0, u1, v1 = 0, 0, img.shape[1], img.shape[0]
        if v1 - v0 < 8 or u1 - u0 < 8:
            print('box not in', c['name']); continue
        crop = img[v0:v1, u0:u1].copy(); s = Hh / crop.shape[0]
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        for i, P in enumerate(polys):
            seg = []
            for a, b2 in zip(P[:-1], P[1:]):
                seg += [a + (b2 - a) * t for t in np.linspace(0, 1, 40)]
            q, z = pr(c, np.array(seg))
            for (qa, za), (qb, zb) in zip(zip(q[:-1], z[:-1]), zip(q[1:], z[1:])):
                if za > 0.3 and zb > 0.3:
                    pa = tuple(((qa - (u0, v0)) * s).astype(int)); pb = tuple(((qb - (u0, v0)) * s).astype(int))
                    cv2.line(crop, pa, pb, cols_[i % len(cols_)], 1, cv2.LINE_AA)
        for lab, X in pts:
            q, z = pr(c, X)
            if z[0] > 0:
                a_, b_ = (q[0] - (u0, v0)) * s
                cv2.circle(crop, (int(a_), int(b_)), 5, (0, 255, 255), 1); cv2.putText(crop, lab, (int(a_) + 6, int(b_) - 4), 0, 0.45, (0, 255, 255), 1)
        cv2.putText(crop, c["name"][:36], (5, 15), 0, 0.45, (0, 255, 0), 1)
        tiles.append(crop)
    rows = []
    for i in range(0, len(tiles), cols):
        rows.append(np.hstack(tiles[i:i + cols]))
    w = max(r.shape[1] for r in rows)
    cv2.imwrite(out, np.vstack([cv2.copyMakeBorder(r, 0, 6, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out)
