import rhinoscriptsyntax as rs, scriptcontext as sc
for lay in ("ShipSDF::run29_own_reconstruction", "ShipSDF::run29_sections"):
    if rs.IsLayer(lay):
        rs.LayerVisible(lay, False)
sc.doc.Views.Redraw()
print("hidden: run29 layers")
