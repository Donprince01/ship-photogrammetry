import rhinoscriptsyntax as rs, scriptcontext as sc
for lay in ("ShipSDF::run23_own_reconstruction", "ShipSDF::run23_sections"):
    if rs.IsLayer(lay):
        rs.LayerVisible(lay, False)
sc.doc.Views.Redraw()
print("hidden: run23 layers")
