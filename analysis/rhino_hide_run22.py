import rhinoscriptsyntax as rs, scriptcontext as sc
for lay in ("ShipSDF::run22_own_reconstruction", "ShipSDF::run22_sections"):
    if rs.IsLayer(lay):
        rs.LayerVisible(lay, False)
sc.doc.Views.Redraw()
print("hidden: run22 layers")
