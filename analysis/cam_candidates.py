"""usage: cam_candidates.py photo excl(comma pts or -) f_list(mm-eq, comma) [overlay f_list]
PnP on the user's clicks at each fixed focal; per solution: rms, camera, height above the mesh below it, inside-mesh test,
clicked points hidden. Overlays: mesh depth edges (red) + clicks (green) / projections (yellow)."""
import sys, csv, ntpath, numpy as np, cv2, torch, torch.nn.functional as Fn
from tools_sil_eval import read_cameras, read_obj
torch.cuda.set_per_process_memory_fraction(0.12); dev = "cuda"
S = "C:/Projects/Turva-Photogrammetry/scratch/"
ba = "work-rs-data2/control-mesh-ba12"
n = sys.argv[1]; excl = set() if sys.argv[2] == "-" else {"point " + k for k in sys.argv[2].split(",")}
flist = [float(f) for f in sys.argv[3].split(",")]; olist = [float(f) for f in sys.argv[4].split(",")] if len(sys.argv) > 4 else []
c = next(c for c in read_cameras(ba) if c["name"] == n); W, H = c["w"], c["h"]; L = max(W, H)
pts = {r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open(f"{ba}/ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
pts.update({r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open("work-rs-data2/shipsdf/cp_overrides_20261219b.csv", encoding="utf-8"))})
cl = {r[1]: (float(r[2]), float(r[3])) for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8"))
      if len(r) >= 4 and ntpath.basename(r[0]) == n and r[1] in pts}
ks_all = sorted(cl, key=lambda k: int(k.split()[1])); ks = [k for k in ks_all if k not in excl]
X = np.array([pts[k] for k in ks]); u = np.array([cl[k] for k in ks]); Xa = np.array([pts[k] for k in ks_all]); ua = np.array([cl[k] for k in ks_all])
V, F = read_obj("work-rs-data2/shipsdf/run30/sdf_recess_obj.obj"); V = np.asarray(V, np.float64); F = np.asarray(F)
Vt = torch.as_tensor(V, dtype=torch.float32, device=dev); Ft = torch.as_tensor(F, device=dev); splat = torch.cat([Vt, Vt[Ft].mean(1)])
T = V[F]; bx0, bx1 = T[:, :, 0].min(1), T[:, :, 0].max(1); by0, by1 = T[:, :, 1].min(1), T[:, :, 1].max(1)
def column(p):
    """z of all mesh crossings of the vertical line through p (sorted)"""
    m = (bx0 <= p[0]) & (bx1 >= p[0]) & (by0 <= p[1]) & (by1 >= p[1]); t = T[m]
    a, b, cc = t[:, 0], t[:, 1], t[:, 2]
    d = (b[:, 1] - cc[:, 1]) * (a[:, 0] - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (a[:, 1] - cc[:, 1])
    ok = np.abs(d) > 1e-12; a, b, cc, d = a[ok], b[ok], cc[ok], d[ok]
    l1 = ((b[:, 1] - cc[:, 1]) * (p[0] - cc[:, 0]) + (cc[:, 0] - b[:, 0]) * (p[1] - cc[:, 1])) / d
    l2 = ((cc[:, 1] - a[:, 1]) * (p[0] - cc[:, 0]) + (a[:, 0] - cc[:, 0]) * (p[1] - cc[:, 1])) / d
    l3 = 1 - l1 - l2; m = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
    return np.sort(l1[m] * a[m, 2] + l2[m] * b[m, 2] + l3[m] * cc[m, 2])
def render(R, t, fx, cx, cy, sc):
    Rt = torch.as_tensor(R, dtype=torch.float32, device=dev); tt = torch.as_tensor(t, dtype=torch.float32, device=dev)
    q = splat @ Rt.T + tt; z = q[:, 2]; ok = z > 0.1
    uu = (fx * q[:, 0] / z.clamp(min=1e-6) + cx) * sc; vv = (fx * q[:, 1] / z.clamp(min=1e-6) + cy) * sc
    Ws, Hs = int(W * sc), int(H * sc); ok &= (uu >= 0) & (uu < Ws) & (vv >= 0) & (vv < Hs)
    zb = torch.full((Hs * Ws,), 1e9, device=dev)
    zb.scatter_reduce_(0, vv[ok].long() * Ws + uu[ok].long(), z[ok], reduce="amin")
    return (-Fn.max_pool2d(-zb.view(1, 1, Hs, Ws), 3, 1, 1)).view(Hs, Ws)
def hidden(R, t, fx, cx, cy):
    sc = min(1.0, 1200 / L); zb = render(R, t, fx, cx, cy, sc); zz = -Fn.max_pool2d(-zb.view(1, 1, *zb.shape), 5, 1, 2).view(zb.shape)
    q = Xa @ R.T + t; pu = (fx * q[:, 0] / q[:, 2] + cx) * sc; pv = (fx * q[:, 1] / q[:, 2] + cy) * sc
    out = []
    for i, k in enumerate(ks_all):
        if q[i, 2] <= 0.1 or not (0 <= pu[i] < zb.shape[1] and 0 <= pv[i] < zb.shape[0]): continue
        gap = q[i, 2] - float(zz[int(pv[i]), int(pu[i])])
        if gap > max(0.6, 0.03 * q[i, 2]): out.append(k.split()[1])
    return out
sols = {}
print(f"{n}: {len(ks)} clicks used ({len(ks_all)} total), image {W}x{H}")
for feq in flist:
    fx = feq / 36 * L; K = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1.0]])
    ok, rv, tv = cv2.solvePnP(X, u, K, None, flags=cv2.SOLVEPNP_SQPNP)
    ok, rv, tv = cv2.solvePnP(X, u, K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
    R = cv2.Rodrigues(rv)[0]; t = tv[:, 0]; C = -R.T @ t
    e = np.linalg.norm(cv2.projectPoints(Xa, rv, tv, K, None)[0][:, 0] - ua, axis=1)
    col = column(C); below = col[col < C[2]]; above = col[col > C[2]]
    inside = len(above) % 2 == 1
    hid = hidden(R, t, fx, W / 2, H / 2)
    used = np.array([k not in excl for k in ks_all])
    print(f"  {feq:5.1f} mm-eq rms {np.sqrt((e[used] ** 2).mean()):6.1f} px  camera {np.round(C, 2)}  "
          f"{'INSIDE mesh' if inside else 'outside'}  surface below {C[2] - below[-1] if len(below) else float('nan'):5.2f} m  "
          f"hidden {len(hid)} {','.join(hid)}  | excluded pts err: " + " ".join(f"{k.split()[1]}:{e[i]:.0f}" for i, k in enumerate(ks_all) if not used[i]))
    sols[feq] = (R, t, fx)
im0 = cv2.imdecode(np.fromfile(f"{ba}/dense/images/{n}", np.uint8), cv2.IMREAD_COLOR)
for feq in olist:
    R, t, fx = sols[feq]; sc = min(1.0, 1100 / H); zb = render(R, t, fx, W / 2, H / 2, sc).cpu().numpy()
    im = cv2.resize(im0, (zb.shape[1], zb.shape[0]), interpolation=cv2.INTER_AREA)
    lz = np.log(np.minimum(zb, 300)); ed = np.zeros_like(lz, bool)
    ed[:, 1:] |= np.abs(np.diff(lz, axis=1)) > 0.06; ed[1:, :] |= np.abs(np.diff(lz, axis=0)) > 0.06
    im[ed] = (0.35 * im[ed] + 0.65 * np.array([40, 40, 255])).astype(np.uint8)
    q = Xa @ R.T + t; pr = np.c_[fx * q[:, 0] / q[:, 2] + W / 2, fx * q[:, 1] / q[:, 2] + H / 2] * sc
    for i, k in enumerate(ks_all):
        a = tuple((ua[i] * sc).astype(int)); b = tuple(pr[i].astype(int))
        cv2.circle(im, a, 5, (0, 255, 0), 2); cv2.line(im, a, b, (0, 255, 255), 1); cv2.putText(im, k.split()[1], (a[0] + 6, a[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    cv2.putText(im, f"{feq:.0f} mm-eq", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.imwrite(S + f"cand_{n[:12]}_{feq:.0f}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])
