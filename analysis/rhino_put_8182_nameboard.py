import rhinoscriptsyntax as rs, scriptcontext as sc, Rhino
LAY = "Turva_CP_2026-12-19b::estimated_81_86"
DATA = [('81 (est)', 52458.09997952878, 6625.052343177448, 23295.292010213947, 'point 81  ROUGH ESTIMATE, not measured (no clicks yet): top AFT corner of the TURVA name board frame (redefined 2026-12-19, was the recessed door-frame corner); from the rays of my marks in ep_vartiolaiva-turva.jpg and commons_Turva_Lippujuhlan_..._11.jpg (one mirrored onto the other, starboard camera offset corrected); y about 40 cm uncertain (agrees with the run26 surface at that height), x/z about 10 cm'), ('82 (est)', 52460.78842958677, -6611.789574165476, 23313.662945868182, 'point 82  ROUGH ESTIMATE, not measured (no clicks yet): top AFT corner of the TURVA name board frame (redefined 2026-12-19, was the recessed door-frame corner); from the rays of my marks in ep_vartiolaiva-turva.jpg and commons_Turva_Lippujuhlan_..._11.jpg (one mirrored onto the other, starboard camera offset corrected); y about 40 cm uncertain (agrees with the run26 surface at that height), x/z about 10 cm (mirror of 81)')]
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
print("replaced %d objects; layer now has %d objects" % (len(old), len(objs)))
for o in objs:
    if isinstance(o.Geometry, Rhino.Geometry.Point):
        p = o.Geometry.Location
        print("  %s  (%.0f, %.0f, %.0f) mm, %.0f mm from the run26 mesh" % (o.Attributes.Name.split("  ")[0], p.X, p.Y, p.Z, p.DistanceTo(mesh.ClosestPoint(p))))
