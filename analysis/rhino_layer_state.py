import Rhino, scriptcontext as sc
out = []
for L in sc.doc.Layers:
    if L.IsDeleted:
        continue
    objs = sc.doc.Objects.FindByLayer(L) or []
    nv = 0
    for o in objs:
        g = o.Geometry
        if isinstance(g, Rhino.Geometry.Mesh):
            nv += g.Vertices.Count
    out.append("%s|vis=%s|objs=%d|meshverts=%d" % (L.FullPath, L.IsVisible, len(objs), nv))
print("\n".join(out))
