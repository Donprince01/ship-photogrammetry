"""83/84 again: rays from both photos (84 mirrored), starboard camera offset corrected with the 81/82 + 85/86 mirror
pairs -> one point, 84 = its mirror. Rhino: replace only my 83/84 objects on Turva_CP_2026-12-19b::estimated_81_86."""
import csv, json, sys, numpy as np, torch
import tools_shipsdf as T
S = "C:/Projects/Turva-Photogrammetry/scratch"
cams = np.load(f"{S}/cams_81_86.npy", allow_pickle=True)[0]
est = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{S}/est_81_86_b.csv", encoding="utf-8"))}
def ray(cam, uv):
    R, t, (f, cx, cy, kk) = cam; a, b = (uv[0] - cx) / f, (uv[1] - cy) / f
    C = -R.T @ t; D = R.T @ np.array([a, b, 1.0]); return C, D / np.linalg.norm(D)
C1, D1 = ray(cams["ep_vartiolaiva-turva.jpg"], (3090.5, 1467.0))
C2, D2 = ray(cams["commons_turva_lippujuhlan_p_iv_n_2017_laivastoesittely_11.jpg"], (2790.0, 2088.0))
M = np.diag([1, -1, 1.0]); C2m, D2m = M @ C2, M @ D2
sh = ((est["point 81"] - M @ est["point 82"]) + (est["point 85"] - M @ est["point 86"])) / 2; sh[1] = 0; C2m = C2m + sh
w = C1 - C2m; a, b, c, d, e = D1 @ D1, D1 @ D2m, D2m @ D2m, D1 @ w, D2m @ w
s = (b * e - c * d) / (a * c - b * b); u = (a * e - b * d) / (a * c - b * b); P = (C1 + s * D1 + C2m + u * D2m) / 2
pts = {"point 83": P, "point 84": M @ P}
ck = torch.load("work-rs-data2/shipsdf/run26/model.pt", map_location="cpu", weights_only=False)
bb = ck["model"]["bend"].numpy().astype(float)
tf = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json")); s_, R_, t_ = tf["s"], np.array(tf["R"]), np.array(tf["t"])
txt = ("ROUGH ESTIMATE, not measured (no clicks yet): aft outer end of the wheelhouse roof edge, from the rays of my marks in "
       "ep_vartiolaiva-turva.jpg and commons_Turva_Lippujuhlan_..._11.jpg (one mirrored onto the other; starboard camera offset corrected "
       "with the 81/82 and 85/86 pairs); sideways (y) about 40 cm uncertain, x/z about 10 cm; the run26 model has no roof lip here")
data = []
for lab, p in pts.items():
    p = p.copy(); xn = (p[0] - T.CENTER_F[0]) / T.SCALE; p[1] -= (bb[0] + bb[1] * xn + bb[2] * xn * xn) * T.SCALE
    q = (s_ * R_ @ p + t_) * 1000.0
    data.append((lab.split()[1] + " (est)", float(q[0]), float(q[1]), float(q[2]), f"{lab}  {txt}" + ("" if lab == "point 83" else " (mirror of 83)")))
    print(f"{lab}: BA ({pts[lab][0]:.3f}, {pts[lab][1]:.3f}, {pts[lab][2]:.3f}) -> Rhino ({q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f}) mm")
with open(f"{S}/est_8384_c.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f); wr.writerow(["point", "x", "y", "z"]); [wr.writerow([k, *[f"{v:.4f}" for v in p]]) for k, p in pts.items()]
script = '''import rhinoscriptsyntax as rs, scriptcontext as sc, Rhino
LAY = "Turva_CP_2026-12-19b::estimated_81_86"
DATA = %s
i = sc.doc.Layers.FindByFullPath(LAY, -1)
if i < 0: raise Exception("layer missing")
old = [o.Id for o in (sc.doc.Objects.FindByLayer(sc.doc.Layers[i]) or []) if (o.Attributes.Name or "").split("  ")[0] in ("point 83", "point 84")]
if old: rs.DeleteObjects(old)          # only my own 83/84 estimates
for label, x, y, z, name in DATA:
    p = rs.AddPoint((x, y, z)); rs.ObjectLayer(p, LAY); rs.ObjectName(p, name)
    d = rs.AddTextDot(label, (x, y, z)); rs.ObjectLayer(d, LAY); rs.ObjectName(d, name)
sc.doc.Views.Redraw()
mesh = [o.Geometry for o in (sc.doc.Objects.FindByLayer(sc.doc.Layers[sc.doc.Layers.FindByFullPath("ShipSDF::run26_own_reconstruction", -1)]) or []) if isinstance(o.Geometry, Rhino.Geometry.Mesh)][0]
objs = list(sc.doc.Objects.FindByLayer(sc.doc.Layers[i]) or [])
print("replaced %%d objects; layer now has %%d objects" %% (len(old), len(objs)))
for o in objs:
    if isinstance(o.Geometry, Rhino.Geometry.Point):
        p = o.Geometry.Location
        print("  %%s  (%%.0f, %%.0f, %%.0f) mm, %%.0f mm from the run26 mesh" %% (o.Attributes.Name.split("  ")[0], p.X, p.Y, p.Z, p.DistanceTo(mesh.ClosestPoint(p))))
''' % repr(data)
open(sys.argv[1], "w", encoding="utf-8").write(script)
