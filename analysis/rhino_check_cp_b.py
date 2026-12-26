import rhinoscriptsyntax as rs, scriptcontext as sc, Rhino
def on_layer(path):
    i = sc.doc.Layers.FindByFullPath(path, -1)
    return list(sc.doc.Objects.FindByLayer(sc.doc.Layers[i]) or []) if i >= 0 else []
mesh = [o.Geometry for o in on_layer("ShipSDF::run26_own_reconstruction") if isinstance(o.Geometry, Rhino.Geometry.Mesh)][0]
P = "Turva_CP_2026-12-19b"
for sub in ("used", "new_88_89", "left_out"):
    objs = on_layer(P + "::" + sub)
    pts = [o for o in objs if isinstance(o.Geometry, Rhino.Geometry.Point)]
    print("%s: %d points, %d text dots" % (sub, len(pts), len(objs) - len(pts)))
    for o in pts:
        lab = o.Attributes.Name.split("  ")[0]
        if lab in ("point 57", "point 87", "point 88", "point 89"):
            p = o.Geometry.Location
            print("   %s  (%.0f, %.0f, %.0f) mm, %.0f mm from the run26 mesh" % (lab, p.X, p.Y, p.Z, p.DistanceTo(mesh.ClosestPoint(p))))
print("visible:", [(l, rs.LayerVisible(l)) for l in (P, P + "::used", P + "::new_88_89", P + "::left_out", "Turva_CP_2026-12-19", "ShipSDF::run26_own_reconstruction")])
