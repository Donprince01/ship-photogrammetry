import rhinoscriptsyntax as rs, scriptcontext as sc
for lay in ("ShipSDF::run26_own_reconstruction", "ShipSDF::run26_sections"):
    if rs.IsLayer(lay):
        rs.LayerVisible(lay, False)
sc.doc.Views.Redraw()
print("hidden: run26 layers")
