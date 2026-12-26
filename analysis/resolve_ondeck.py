"""Re-solve on-deck cameras with a normal (non-tele) lens: PnP on the user's clicks, focal scanned 16-40 mm-eq (or EXIF).
Reports reprojection RMS and how many clicked points the run30 mesh hides from each solution."""
import sys, csv, ntpath, json, numpy as np, cv2, torch, torch.nn.functional as Fn
from collections import defaultdict
from tools_sil_eval import read_cameras, read_obj
torch.cuda.set_per_process_memory_fraction(0.12); dev = "cuda"
ba = "work-rs-data2/control-mesh-ba12"
cams = {c["name"]: c for c in read_cameras(ba)}
pts = {r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open(f"{ba}/ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
pts.update({r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open("work-rs-data2/shipsdf/cp_overrides_20261219b.csv", encoding="utf-8"))})
cl = defaultdict(dict)
for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8")):
    if len(r) >= 4 and r[1] in pts: cl[ntpath.basename(r[0])][r[1]] = (float(r[2]), float(r[3]))
V, F = read_obj("work-rs-data2/shipsdf/run30/sdf_recess_obj.obj")
Vt = torch.as_tensor(V, dtype=torch.float32, device=dev); Ft = torch.as_tensor(F, device=dev)
splat = torch.cat([Vt, Vt[Ft].mean(1)])
def hidden(R, t, fx, cx, cy, W, H, X):
    Rt = torch.as_tensor(R, dtype=torch.float32, device=dev); tt = torch.as_tensor(t, dtype=torch.float32, device=dev)
    C = -Rt.T @ tt
    def pj(P):
        q = P @ Rt.T + tt; z = q[:, 2].clamp(min=1e-6)
        return fx * q[:, 0] / z + cx, fx * q[:, 1] / z + cy, q[:, 2], (P - C).norm(dim=1)
    u, v, z, d = pj(splat); ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    sc = min(1.0, (1 / 0.08) / (fx / float(d[ok].median()))); Ws, Hs = max(8, int(W * sc)), max(8, int(H * sc))
    zb = torch.full((Hs * Ws,), 1e9, device=dev)
    zb.scatter_reduce_(0, (v[ok] * sc).long().clamp(0, Hs - 1) * Ws + (u[ok] * sc).long().clamp(0, Ws - 1), d[ok], reduce="amin")
    zb = -Fn.max_pool2d(-zb.view(1, 1, Hs, Ws), 5, 1, 2).view(-1)
    pu, pv, pz, pd = pj(torch.as_tensor(X, dtype=torch.float32, device=dev))
    inf = (pz > 0.1) & (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H)
    gap = pd - zb[(pv * sc).long().clamp(0, Hs - 1) * Ws + (pu * sc).long().clamp(0, Ws - 1)]
    return int((inf & (gap > torch.clamp(0.03 * pd, min=0.6))).sum()), int(inf.sum())
def pnp(X, u, fx, cx, cy):
    K = np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1.0]])
    ok, rv, tv = cv2.solvePnP(X, u, K, None, flags=cv2.SOLVEPNP_SQPNP)
    ok, rv, tv = cv2.solvePnP(X, u, K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
    pr, _ = cv2.projectPoints(X, rv, tv, K, None)
    e = np.linalg.norm(pr[:, 0] - u, axis=1)
    return cv2.Rodrigues(rv)[0], tv[:, 0], float(np.sqrt((e ** 2).mean())), e
out = {}
for n in sys.argv[1:]:
    c = cams[n]; W, H = c["w"], c["h"]; L = max(W, H)
    ks = sorted(cl[n]); X = np.array([pts[k] for k in ks], float); u = np.array([cl[n][k] for k in ks], float)
    q = X @ c["R"].T + c["t"]; pr = np.c_[c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]]
    e0 = np.sqrt((np.linalg.norm(pr - u, axis=1) ** 2).mean())
    h0 = hidden(c["R"], c["t"], c["fx"], c["cx"], c["cy"], W, H, X)
    C0 = -c["R"].T @ c["t"]
    print(f"\n{n}: {len(ks)} clicks; BA: {c['fx'] * 36 / L:.1f} mm-eq, C {np.round(C0, 1)}, rms {e0:.1f} px, hidden {h0[0]}/{h0[1]}")
    rows = []
    for feq in np.arange(16, 40.01, 1.0):
        fx = feq / 36 * L
        try:
            R, t, rms, e = pnp(X, u, fx, c["cx"], c["cy"])
        except cv2.error:
            continue
        C = -R.T @ t; h = hidden(R, t, fx, c["cx"], c["cy"], W, H, X)
        rows.append((feq, rms, h[0], C, R, t, fx))
    best = min(rows, key=lambda r: (r[2] > 0, r[1]))
    for feq, rms, hh, C, *_ in rows[::2]:
        print(f"   {feq:4.0f} mm-eq: rms {rms:6.1f} px  hidden {hh}  C {np.round(C, 1)}")
    print(f"   -> best visible: {best[0]:.0f} mm-eq rms {best[1]:.1f} px hidden {best[2]} C {np.round(best[3], 1)}")
    out[n] = dict(f_eq=best[0], rms=best[1], hidden=best[2], C=best[3].tolist(), R=best[4].tolist(), t=best[5].tolist(), fx=best[6],
                  cx=c["cx"], cy=c["cy"], ba_f_eq=c["fx"] * 36 / L, ba_rms=e0, ba_C=C0.tolist())
json.dump(out, open("C:/Projects/Turva-Photogrammetry/scratch/resolve_ondeck.json", "w"), indent=1)
