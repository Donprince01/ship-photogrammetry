import rhinoscriptsyntax as rs, scriptcontext as sc
for lay in ("ShipSDF::run30_own_reconstruction", "ShipSDF::run30_sections"):
    if rs.IsLayer(lay):
        rs.LayerVisible(lay, False)
sc.doc.Views.Redraw()
print("hidden: run30 layers")
