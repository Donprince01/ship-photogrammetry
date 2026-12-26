import rhinoscriptsyntax as rs, scriptcontext as sc
import System.Drawing as SD
LAY = "Turva_CP_2026-12-19b::estimated_81_86"
DATA = [('81 (est)', 52239.0914528661, 6411.924677212093, 22215.2491465595, 'point 81  ROUGH ESTIMATE, not measured (no clicks yet): my mark in ep_vartiolaiva-turva.jpg cast onto the run26 surface; about 10 cm uncertain'), ('82 (est)', 52080.19435438581, -6374.648198963925, 22038.364479661774, 'point 82  ROUGH ESTIMATE, not measured (no clicks yet): my mark in commons_Turva_Lippujuhlan_..._11.jpg cast onto the run26 surface; that camera is weaker, about 20 cm uncertain (16 cm in x, 20 cm in z from mirror 81)'), ('83 (est)', 45933.864790032196, 6454.53990083551, 22400.651649873973, 'point 83  ROUGH ESTIMATE, not measured (no clicks yet): the run26 model has no roof edge there; placed where the ray from ep_vartiolaiva-turva.jpg crosses |y| = 6.5 m (BA); 30 cm or more uncertain'), ('84 (est)', 45950.737721263824, -6446.360785439835, 22482.86708568219, 'point 84  ROUGH ESTIMATE, not measured (no clicks yet): the run26 model has no roof edge there; placed where the ray from commons_Turva_Lippujuhlan_..._11.jpg crosses |y| = 6.5 m (BA); 30 cm or more uncertain'), ('85 (est)', 56900.320618928556, 6481.33935931645, 22217.360651501956, 'point 85  ROUGH ESTIMATE, not measured (no clicks yet): my mark in ep_vartiolaiva-turva.jpg cast onto the run26 surface; about 10 cm uncertain'), ('86 (est)', 56599.179139185726, -6372.787099111645, 22070.08671557179, 'point 86  ROUGH ESTIMATE, not measured (no clicks yet): my mark in commons_Turva_Lippujuhlan_..._11.jpg cast onto the run26 surface; that camera is weaker, about 20 cm uncertain (31 cm in x, 17 cm in z from mirror 85)')]
if not rs.IsLayer("Turva_CP_2026-12-19b"): raise Exception("parent layer missing")
if rs.IsLayer(LAY):
    old = rs.ObjectsByLayer(LAY, False) or []
    if old: rs.DeleteObjects(old)          # only this script's own earlier objects on its own layer
else:
    rs.AddLayer(LAY, SD.Color.FromArgb(230, 200, 0))
for label, x, y, z, name in DATA:
    p = rs.AddPoint((x, y, z)); rs.ObjectLayer(p, LAY); rs.ObjectName(p, name)
    d = rs.AddTextDot(label, (x, y, z)); rs.ObjectLayer(d, LAY); rs.ObjectName(d, name)
rs.LayerVisible(LAY, True)
sc.doc.Views.Redraw()
print("added %d rough points on %s (visible: %s)" % (len(DATA), LAY, rs.LayerVisible(LAY)))
