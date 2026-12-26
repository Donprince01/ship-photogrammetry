import rhinoscriptsyntax as rs, scriptcontext as sc
for lay in ("ShipSDF::run31_own_reconstruction", "ShipSDF::run31_sections"):
    if rs.IsLayer(lay):
        rs.LayerVisible(lay, False)
sc.doc.Views.Redraw()
print("hidden: run31 layers")
