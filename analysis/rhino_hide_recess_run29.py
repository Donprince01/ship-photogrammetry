import rhinoscriptsyntax as rs, scriptcontext as sc
lay = "ShipSDF::run29_recesses"
if rs.IsLayer(lay):
    rs.LayerVisible(lay, False)
sc.doc.Views.Redraw()
print("hidden: " + lay)
