import scriptcontext as sc
i = sc.doc.Layers.FindByFullPath("ShipSDF::run7_own_reconstruction", -1)
if i >= 0:
    lay = sc.doc.Layers[i]; lay.IsVisible = False; lay.CommitChanges(); print("run7 layer hidden (still in the file)")
else:
    print("run7 layer not found")
sc.doc.Views.Redraw()
