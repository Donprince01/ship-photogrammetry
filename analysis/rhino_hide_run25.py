import rhinoscriptsyntax as rs, scriptcontext as sc
for lay in ("ShipSDF::run25_own_reconstruction", "ShipSDF::run25_sections"):
    if rs.IsLayer(lay):
        rs.LayerVisible(lay, False)
sc.doc.Views.Redraw()
print("hidden: run25 layers")
