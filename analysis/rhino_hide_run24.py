import rhinoscriptsyntax as rs, scriptcontext as sc
for lay in ("ShipSDF::run24_own_reconstruction", "ShipSDF::run24_sections"):
    if rs.IsLayer(lay):
        rs.LayerVisible(lay, False)
sc.doc.Views.Redraw()
print("hidden: run24 layers")
