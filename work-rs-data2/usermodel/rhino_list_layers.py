import Rhino
import scriptcontext as sc
doc = sc.doc
print("doc:", doc.Path, "units:", doc.ModelUnitSystem, "modified:", doc.Modified)
from collections import defaultdict
cnt = defaultdict(lambda: defaultdict(int))
bbs = {}
for o in doc.Objects:
    if o.IsDeleted:
        continue
    li = o.Attributes.LayerIndex
    t = str(o.ObjectType)
    cnt[li][t] += 1
    try:
        bb = o.Geometry.GetBoundingBox(True)
        if li in bbs:
            bbs[li].Union(bb)
        else:
            bbs[li] = bb
    except Exception:
        pass
for L in doc.Layers:
    if L.IsDeleted:
        continue
    c = cnt.get(L.Index, {})
    s = ", ".join("%s %d" % (k, v) for k, v in sorted(c.items()))
    bb = bbs.get(L.Index)
    b = ""
    if bb is not None and bb.IsValid:
        b = " bb (%.0f,%.0f,%.0f)-(%.0f,%.0f,%.0f)" % (bb.Min.X, bb.Min.Y, bb.Min.Z, bb.Max.X, bb.Max.Y, bb.Max.Z)
    print("%s | vis=%s locked=%s | %s%s" % (L.FullPath, L.IsVisible, L.IsLocked, s, b))
