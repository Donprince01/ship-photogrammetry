import scriptcontext as sc
def setvis(path, v):
    i = sc.doc.Layers.FindByFullPath(path, -1)
    if i < 0:
        print("missing", path); return
    L = sc.doc.Layers[i]
    if v and L.ParentLayerId:
        p = sc.doc.Layers.FindId(L.ParentLayerId)
        if p is not None and not p.IsVisible:
            p.IsVisible = True; p.CommitChanges()
    L.IsVisible = v; L.CommitChanges()
    print(path, "visible" if v else "hidden")
setvis("ShipSDF::run31_compassfix_photo_texture", True)
setvis("ShipSDF::run31_deckfix_photo_texture", False)
sc.doc.Views.Redraw()
