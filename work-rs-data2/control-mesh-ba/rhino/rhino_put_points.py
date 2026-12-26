import Rhino, scriptcontext as sc, rhinoscriptsyntax as rs, csv
import System.Drawing as SD
LAY = "ControlMesh_BA::photo_points"
if not rs.IsLayer(LAY): rs.AddLayer(LAY, SD.Color.FromArgb(0, 170, 0))
li = sc.doc.Layers.FindByFullPath(LAY, -1)
for o in [o for o in sc.doc.Objects if o.Attributes.LayerIndex == li]: sc.doc.Objects.Delete(o, True)
n = 0
for r in csv.DictReader(open(r"C:\Projects\Turva-Photogrammetry\work-rs-data2\control-mesh-ba\ba-points.csv")):
    p = Rhino.Geometry.Point3d(float(r["x"]) * 1000, float(r["y"]) * 1000, float(r["z"]) * 1000)
    a = Rhino.DocObjects.ObjectAttributes(); a.LayerIndex = li; a.Name = "photo " + r["point"]
    sc.doc.Objects.AddPoint(p, a)
    sc.doc.Objects.AddTextDot(Rhino.Geometry.TextDot("p" + r["point"].split()[-1], p), a); n += 1
sc.doc.Views.Redraw(); print("points", n)
