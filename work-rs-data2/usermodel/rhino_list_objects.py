import Rhino
import scriptcontext as sc
doc = sc.doc
skip = set()
rows = []
for o in doc.Objects:
    if o.IsDeleted:
        continue
    L = doc.Layers[o.Attributes.LayerIndex]
    g = o.Geometry
    bb = g.GetBoundingBox(True)
    t = str(o.ObjectType)
    extra = ""
    if isinstance(g, Rhino.Geometry.Brep):
        extra = "faces %d solid %s" % (g.Faces.Count, g.IsSolid)
    elif isinstance(g, Rhino.Geometry.Extrusion):
        extra = "extrusion"
    elif isinstance(g, Rhino.Geometry.Curve):
        extra = "curve closed %s planar %s len %.0f" % (g.IsClosed, g.IsPlanar(), g.GetLength())
    elif isinstance(g, Rhino.Geometry.InstanceReferenceGeometry):
        idef = doc.InstanceDefinitions.FindId(g.ParentIdefId)
        extra = "block %s" % (idef.Name if idef else "?")
    hid = o.IsHidden
    rows.append((L.FullPath, t, o.Attributes.Name or "", hid, extra, bb.Min.X, bb.Min.Y, bb.Min.Z, bb.Max.X, bb.Max.Y, bb.Max.Z, str(o.Id)))
rows.sort()
for r in rows:
    if r[1] == "Curve":
        continue
    print("%s|%s|%s|hid=%s|%s|(%.0f,%.0f,%.0f)-(%.0f,%.0f,%.0f)|%s" % r)
# curves summarized by layer and rough bbox clusters
import collections
cc = collections.defaultdict(list)
for r in rows:
    if r[1] == "Curve":
        cc[r[0]].append(r)
for k, v in cc.items():
    xs = [r[5] for r in v] + [r[8] for r in v]
    ys = [r[6] for r in v] + [r[9] for r in v]
    zs = [r[7] for r in v] + [r[10] for r in v]
    print("CURVES %s n=%d x %.0f..%.0f y %.0f..%.0f z %.0f..%.0f hidden %d" % (k, len(v), min(xs), max(xs), min(ys), max(ys), min(zs), max(zs), sum(1 for r in v if r[3])))
for idf in doc.InstanceDefinitions:
    if idf.IsDeleted:
        continue
    print("IDEF", idf.Name, "objects", len(idf.GetObjects()), "refs", len(idf.GetReferences(1)))
