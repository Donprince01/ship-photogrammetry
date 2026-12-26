import rhinoscriptsyntax as rs, scriptcontext as sc, Rhino
LAY = "Turva_CP_2026-12-19b::estimated_81_86"
DATA = [('83 (est)', 45857.802740910476, 4899.763514366534, 22591.73614954637, 'point 83  ROUGH ESTIMATE, not measured (no clicks yet): aft outer end of the wheelhouse roof edge, from the rays of my marks in ep_vartiolaiva-turva.jpg and commons_Turva_Lippujuhlan_..._11.jpg (one mirrored onto the other; starboard camera offset corrected with the 81/82 and 85/86 pairs); sideways (y) about 40 cm uncertain, x/z about 10 cm; the run26 model has no roof lip here'), ('84 (est)', 45859.79131839816, -4891.188624264248, 22605.324659015296, 'point 84  ROUGH ESTIMATE, not measured (no clicks yet): aft outer end of the wheelhouse roof edge, from the rays of my marks in ep_vartiolaiva-turva.jpg and commons_Turva_Lippujuhlan_..._11.jpg (one mirrored onto the other; starboard camera offset corrected with the 81/82 and 85/86 pairs); sideways (y) about 40 cm uncertain, x/z about 10 cm; the run26 model has no roof lip here (mirror of 83)')]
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
print("replaced %d objects; layer now has %d objects" % (len(old), len(objs)))
for o in objs:
    if isinstance(o.Geometry, Rhino.Geometry.Point):
        p = o.Geometry.Location
        print("  %s  (%.0f, %.0f, %.0f) mm, %.0f mm from the run26 mesh" % (o.Attributes.Name.split("  ")[0], p.X, p.Y, p.Z, p.DistanceTo(mesh.ClosestPoint(p))))
