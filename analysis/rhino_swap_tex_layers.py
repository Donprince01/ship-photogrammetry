import Rhino, scriptcontext as sc
def setvis(path, vis):
    i = sc.doc.Layers.FindByFullPath(path, -1)
    if i < 0:
        return "missing " + path
    L = sc.doc.Layers[i]
    L.IsVisible = vis
    try:
        L.SetPersistentVisibility(vis)
    except Exception:
        pass
    sc.doc.Layers.Modify(L, i, True)
    return path + " visible=" + str(sc.doc.Layers[i].IsVisible)
print(setvis("ShipSDF::run30_recess_objects_photo_texture", True))
print(setvis("ShipSDF::run30_recesses_photo_texture", False))
sc.doc.Views.Redraw()
