import rhinoscriptsyntax as rs, scriptcontext as sc
for lay in ("ShipSDF::RUNNAME_own_reconstruction", "ShipSDF::RUNNAME_sections"):
    if rs.IsLayer(lay):
        rs.LayerVisible(lay, False)
sc.doc.Views.Redraw()
print("hidden: RUNNAME layers")
