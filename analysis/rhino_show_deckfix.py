import scriptcontext as sc
NEW = "ShipSDF::run31_deckfix_photo_texture"
OLD = "ShipSDF::run31_recess_objects_photo_texture"
a = sc.doc.Layers.FindByFullPath(NEW, -1)
b = sc.doc.Layers.FindByFullPath(OLD, -1)
if a >= 0:
    L = sc.doc.Layers[a]; L.IsVisible = True; L.SetPersistentVisibility(True); sc.doc.Layers.Modify(L, a, True)
if b >= 0:
    L = sc.doc.Layers[b]; L.IsVisible = False; L.SetPersistentVisibility(False); sc.doc.Layers.Modify(L, b, True)
sc.doc.Views.Redraw()
print("shown", NEW, a, "hidden", OLD, b)
