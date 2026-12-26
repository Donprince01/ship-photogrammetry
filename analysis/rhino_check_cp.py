import rhinoscriptsyntax as rs, scriptcontext as sc, Rhino
def on_layer(path):
    i = sc.doc.Layers.FindByFullPath(path, -1)
    return list(sc.doc.Objects.FindByLayer(sc.doc.Layers[i]) or []) if i >= 0 else []
mesh = [o.Geometry for o in on_layer("ShipSDF::run26_own_reconstruction") if isinstance(o.Geometry, Rhino.Geometry.Mesh)][0]
res = []
for lay in ("Turva_CP_2026-12-19::used", "Turva_CP_2026-12-19::left_out"):
    for o in on_layer(lay):
        if isinstance(o.Geometry, Rhino.Geometry.Point):
            p = o.Geometry.Location
            res.append((p.DistanceTo(mesh.ClosestPoint(p)), o.Attributes.Name, lay.split("::")[-1]))
res.sort()
d = [r[0] for r in res if r[2] == "used"]
print("used points: %d, distance to the run26 mesh (mm): median %.0f, p90 %.0f, max %.0f" % (len(d), d[len(d) // 2], d[int(len(d) * 0.9)], d[-1]))
print("largest:", ["%s %.0f mm" % (r[1].split("  ")[0], r[0]) for r in res[-6:]])
print("visible:", [(l, rs.LayerVisible(l)) for l in ("Turva_CP_2026-12-19", "Turva_CP_2026-12-19::used", "Turva_CP_2026-12-19::left_out", "Turva_GCP", "MS_v2", "ShipSDF::run26_own_reconstruction")])
