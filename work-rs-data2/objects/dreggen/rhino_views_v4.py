import Rhino, scriptcontext as sc, rhinoscriptsyntax as rs
import System.Drawing as SD
from Rhino.Geometry import Point3d, Vector3d, Plane, TextDot
PICS = [('dreggen v4 true view starboard side', 'C:\\Projects\\Turva-Photogrammetry\\work-rs-data2\\objects\\dreggen\\v4f\\ortho\\dreggen_v4_true_s.png', [18520.571, -12920.075, 7947.232], [0.9999985428101446, 0.00017482348140713128, -0.0016981797130511177], [0.0016979354121423368, 0.0013882054647524466, 0.9999975949475698], 16920.16554341099, 7760.451290616766), ('dreggen v4 true view port side', 'C:\\Projects\\Turva-Photogrammetry\\work-rs-data2\\objects\\dreggen\\v4f\\ortho\\dreggen_v4_true_p.png', [35435.471, 12884.87, 7882.689], [-0.9999985428101446, -0.00017482348140723876, 0.001698179713051171], [0.001697935412141868, 0.0013882054647524464, 0.9999975949475698], 16920.165543410993, 7760.4512906167665)]
PTS = [('100', 28086.63, -7262.33, 14091.29), ('101', 27106.31, -7265.12, 13621.13), ('90', 24016.17, -8259.0, 13846.86), ('91', 26651.74, -8245.37, 13885.44), ('92', 27106.13, -8279.62, 14083.21), ('93', 28087.42, -8260.32, 13634.43), ('98', 26651.45, -7267.54, 13877.67), ('99', 24025.3, -7271.01, 13861.49), ('94', 25318.99, -8260.07, 14677.45), ('95', 34786.07, -7420.03, 14610.59), ('96', 29867.54, -7396.11, 10952.04), ('97', 22913.29, -8256.68, 14586.27), ('102', 25100.43, -7265.77, 14656.6)]
LAYV, LAYP, SHOW = "ShipSDF::dreggen_v4_true_views", "ShipSDF::dreggen_points", False
if not rs.IsLayer("ShipSDF"): rs.AddLayer("ShipSDF")
def layer(name, col):
    new = not rs.IsLayer(name)
    if new: rs.AddLayer(name, col)
    i = sc.doc.Layers.FindByFullPath(name, -1)
    for o in list(sc.doc.Objects.FindByLayer(sc.doc.Layers[i]) or []): sc.doc.Objects.Delete(o, True)      # my own earlier copy
    return i, new
if PICS:
    i, newv = layer(LAYV, SD.Color.FromArgb(90, 90, 90))
    for name, tex, o_, r_, u_, w, h in PICS:
        g = sc.doc.Objects.AddPictureFrame(Plane(Point3d(*o_), Vector3d(*r_), Vector3d(*u_)), tex, False, w, h, True, False)
        ob = sc.doc.Objects.Find(g); a = ob.Attributes.Duplicate(); a.LayerIndex = i; a.Name = name; sc.doc.Objects.ModifyAttributes(ob, a, True)
        m = sc.doc.Materials[a.MaterialIndex]
        t = m.GetBitmapTexture()
        m.AlphaTransparency = True; m.CommitChanges()
        print(name, "picture" if g else "FAILED", round(w), "x", round(h), "mm", t.FileName if t else "")
    rs.LayerVisible(LAYV, SHOW)
if PTS:
    i, newp = layer(LAYP, SD.Color.FromArgb(230, 60, 200))
    for lab, x, y, z in PTS:
        a = Rhino.DocObjects.ObjectAttributes(); a.LayerIndex = i; a.Name = "point " + lab
        sc.doc.Objects.AddPoint(Point3d(x, y, z), a); d = TextDot(lab, Point3d(x, y, z)); d.FontHeight = 11; sc.doc.Objects.AddTextDot(d, a)
    rs.LayerVisible(LAYP, SHOW)
    print(len(PTS), "points on", LAYP)
sc.doc.Views.Redraw()
