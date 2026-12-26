import rhinoscriptsyntax as rs, scriptcontext as sc
for lay in ("ShipSDF::run28_own_reconstruction", "ShipSDF::run28_sections"):
    if rs.IsLayer(lay):
        rs.LayerVisible(lay, False)
sc.doc.Views.Redraw()
print("hidden: run28 layers")
