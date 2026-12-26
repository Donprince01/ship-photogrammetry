import rhinoscriptsyntax as rs, scriptcontext as sc
for lay, vis in (("ShipSDF::run22_own_reconstruction", False), ("ShipSDF::run22_sections", False),
                 ("ShipSDF::run26_sections", False), ("ShipSDF::run26_own_reconstruction", True)):
    if rs.IsLayer(lay):
        rs.LayerVisible(lay, vis)
sc.doc.Views.Redraw()
print([(l, rs.LayerVisible(l)) for l in rs.LayerNames() if l.startswith("ShipSDF::") and l.count("::") == 1 and rs.LayerVisible(l)])
