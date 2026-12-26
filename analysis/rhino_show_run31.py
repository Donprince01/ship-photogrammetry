import Rhino, scriptcontext as sc
d = sc.doc
P = "ShipSDF::run31_recess_objects_photo_texture"
i = d.Layers.FindByFullPath(P, -1)
if i < 0:
    print("missing " + P)
else:
    par = d.Layers.FindByFullPath("ShipSDF", -1)
    print("before: ShipSDF visible=%s, run31 layer visible=%s" % (d.Layers[par].IsVisible, d.Layers[i].IsVisible))
    L = d.Layers[i]
    L.IsVisible = True
    try:
        L.SetPersistentVisibility(True)
    except Exception:
        pass
    d.Layers.Modify(L, i, True)
    d.Views.Redraw()
    print("after: run31 layer visible=%s" % d.Layers[i].IsVisible)
    objs = d.Objects.FindByLayer(d.Layers[i])
    print("objects on layer: %d" % len(objs))
    v = d.Views.ActiveView
    vp = v.ActiveViewport
    for o in objs:
        bb = o.Geometry.GetBoundingBox(True)
        print("object visible=%s hidden=%s | bbox x %.0f..%.0f mm | in active view frustum: %s" % (
            o.Visible, o.IsHidden, bb.Min.X, bb.Max.X, vp.IsVisible(bb)))
        m = d.Materials[o.Attributes.MaterialIndex] if o.Attributes.MaterialIndex >= 0 else None
        if m is not None:
            t = m.GetBitmapTexture()
            print("material: %s | texture: %s" % (m.Name, t.FileName if t else "none"))
    print("active view: %s | display mode: %s" % (vp.Name, vp.DisplayMode.EnglishName))
