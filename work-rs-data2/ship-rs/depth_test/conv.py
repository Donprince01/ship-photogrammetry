# which depth does RealityScan store? export three wide-angle photos of the lifeboat project and compare with the mesh
import glob, os, subprocess, sys
import numpy as np, tools_exr as E, tools_ship_points as SP
from tools_sil_eval import read_obj
root = os.path.abspath("."); P = os.path.join(root, "work-rs-data2", "objects", "lifeboat", "rsp1"); T = os.path.join(root, "work-rs-data2", "ship-rs", "depth_test"); X = np.array([41.2, 9.0, 13.2])
names = {l.split()[9] for l in open(P + "/input/images.txt", encoding="utf-8") if not l.startswith("#") and len(l.split()) == 10}; q = []; cams = {c["name"]: c for c in SP.cameras()}
for n in names:
    c = cams[n]; p = np.asarray(c["R"]) @ X + np.asarray(c["t"]); a = np.degrees(np.arctan(np.hypot(p[0], p[1]) / p[2])); u, v = c["fx"] * p[0] / p[2] + c["cx"], c["fy"] * p[1] / p[2] + c["cy"]
    if 30 < u < c["w"] - 30 and 30 < v < c["h"] - 30: q.append((a, n, round(float(p[2]), 1)))
q.sort(reverse=True); sel = q[:3]; print("photos (angle off the axis, distance m):", sel)
A = [x for i, (_, n, _) in enumerate(sel) for x in ["-selectImage", os.path.join(P, "input", n)] + (["union"] if i else [])]
print(subprocess.run([sys.executable, T + "/rs_small.py", T + "/exp2.log", "--limit", "75", "--", "-load", P + "/ship-rs.rsproj", "-deselectAllImages"] + A + ["-exportDepthAndMask", T + "/exp1", T + "/depth_export.xml", "-quit"], capture_output=True, text=True).stdout)
V, F = read_obj(P + "/export/ship-rs.obj", yup=True); V, F = np.asarray(V, float), np.asarray(F, int); rng = np.random.default_rng(0)
for f in sorted(glob.glob(T + "/exp1/*.exr")):
    c = cams[os.path.basename(f)[:-10]]; D = E.read(f)[1]["Y"]; q = V @ np.asarray(c["R"]).T + np.asarray(c["t"]); n = 3_000_000; ar = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1); j = rng.choice(len(F), n, p=ar / ar.sum()); r = rng.random((n, 2)); s = r.sum(1) > 1; r[s] = 1 - r[s]
    p = q[F[j, 0]] * (1 - r.sum(1))[:, None] + q[F[j, 1]] * r[:, :1] + q[F[j, 2]] * r[:, 1:]
    for sh, lab in ((0.0, "floor(u)"), (0.5, "round(u)")):
        u, v = np.floor(c["fx"] * p[:, 0] / p[:, 2] + c["cx"] + sh).astype(int), np.floor(c["fy"] * p[:, 1] / p[:, 2] + c["cy"] + sh).astype(int); k = (u >= 0) & (v >= 0) & (u < D.shape[1]) & (v < D.shape[0]) & (p[:, 2] > 0); Z = np.full(D.shape, np.inf); np.minimum.at(Z, (v[k], u[k]), p[k, 2]); ok = np.isfinite(Z) & (D < 1e30)
        vv, uu = np.nonzero(ok); g = np.sqrt(1 + ((uu + .5 - c["cx"]) / c["fx"]) ** 2 + ((vv + .5 - c["cy"]) / c["fy"]) ** 2); d, z = D[ok].astype(float), Z[ok]
        print(os.path.basename(f)[:30].encode("ascii", "replace").decode(), D.shape, (c["h"], c["w"]), lab, "pixels", len(d), "| angle factor %.4f | value / straight depth %.5f | value / ray length %.5f | left over %.2f cm" % (np.median(g), np.median(d / z), np.median(d / (z * g)), 100 * np.median(np.abs(d - z * np.median(d / z)))))
