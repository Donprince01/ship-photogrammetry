import rhinoscriptsyntax as rs, scriptcontext as sc
for lay in ("ShipSDF::run27_own_reconstruction", "ShipSDF::run27_sections"):
    if rs.IsLayer(lay):
        rs.LayerVisible(lay, False)
sc.doc.Views.Redraw()
print("hidden: run27 layers")
