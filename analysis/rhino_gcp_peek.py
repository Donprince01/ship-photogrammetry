import rhinoscriptsyntax as rs, scriptcontext as sc, Rhino
st = Rhino.DocObjects.ObjectEnumeratorSettings(); st.HiddenObjects = True; st.VisibleFilter = False; st.LockedObjects = True
n = 0
for o in sc.doc.Objects.GetObjectList(st):
    lay = sc.doc.Layers[o.Attributes.LayerIndex].FullPath
    if lay == "Turva_GCP::used" and n < 6:
        g = o.Geometry
        if isinstance(g, Rhino.Geometry.TextDot): print("dot", repr(g.Text), g.Point, o.Attributes.Name); n += 1
        elif isinstance(g, Rhino.Geometry.Point): print("pt", g.Location, o.Attributes.Name); n += 1
        elif isinstance(g, Rhino.Geometry.Curve): print("crv", g.PointAtStart, g.PointAtEnd, o.Attributes.Name); n += 1
print("layer colour used:", rs.LayerColor("Turva_GCP::used"))
