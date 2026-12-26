"""Replace only my 81/82 rough points on Turva_CP_2026-12-19b::estimated_81_86 with the name-board corner estimate."""
import json, sys, numpy as np, torch
import tools_shipsdf as T
S = "C:/Projects/Turva-Photogrammetry/scratch"
P = np.load(f"{S}/nameboard_P.npy"); M = np.diag([1, -1, 1.0])
pts = {"point 81": P, "point 82": M @ P}
ck = torch.load("work-rs-data2/shipsdf/run26/model.pt", map_location="cpu", weights_only=False)
bb = ck["model"]["bend"].numpy().astype(float)
tf = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json")); s_, R_, t_ = tf["s"], np.array(tf["R"]), np.array(tf["t"])
txt = ("ROUGH ESTIMATE, not measured (no clicks yet): top AFT corner of the TURVA name board frame (redefined 2026-12-19, was the "
       "recessed door-frame corner); from the rays of my marks in ep_vartiolaiva-turva.jpg and commons_Turva_Lippujuhlan_..._11.jpg "
       "(one mirrored onto the other, starboard camera offset corrected); y about 40 cm uncertain (agrees with the run26 surface at that height), x/z about 10 cm")
data = []
for lab, p in pts.items():
    p = p.copy(); xn = (p[0] - T.CENTER_F[0]) / T.SCALE; p[1] -= (bb[0] + bb[1] * xn + bb[2] * xn * xn) * T.SCALE
    q = (s_ * R_ @ p + t_) * 1000.0
    data.append((lab.split()[1] + " (est)", float(q[0]), float(q[1]), float(q[2]), f"{lab}  {txt}" + (" (mirror of 81)" if lab == "point 82" else "")))
    print(f"{lab}: BA ({pts[lab][0]:.3f}, {pts[lab][1]:.3f}, {pts[lab][2]:.3f}) -> Rhino ({q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f}) mm")
script = '''import rhinoscriptsyntax as rs, scriptcontext as sc, Rhino
LAY = "Turva_CP_2026-12-19b::estimated_81_86"
DATA = %s
i = sc.doc.Layers.FindByFullPath(LAY, -1)
if i < 0: raise Exception("layer missing")
old = [o.Id for o in (sc.doc.Objects.FindByLayer(sc.doc.Layers[i]) or []) if (o.Attributes.Name or "").split("  ")[0] in ("point 81", "point 82")]
if old: rs.DeleteObjects(old)          # only my own 81/82 estimates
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
