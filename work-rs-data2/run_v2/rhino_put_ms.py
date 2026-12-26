import rhinoscriptsyntax as rs
import Rhino
import scriptcontext as sc
import System.Drawing as SD

D = r"C:\Projects\Turva-Photogrammetry\work-rs-data2\run_v2\\"
top = "MS_v2"
for name, col in ((top, (120, 120, 120)), (top + "::tie_points", (90, 90, 160)), (top + "::photo_points", (230, 80, 0)),
                  (top + "::cameras", (0, 150, 0))):
    if not rs.IsLayer(name):
        rs.AddLayer(name, SD.Color.FromArgb(*col))

# tie points (metres -> mm), coloured
pc = Rhino.Geometry.PointCloud()
for line in open(D + "ms_tiepoints_ship.xyz"):
    q = line.split()
    pc.Add(Rhino.Geometry.Point3d(float(q[0]) * 1000, float(q[1]) * 1000, float(q[2]) * 1000),
           SD.Color.FromArgb(int(q[3]), int(q[4]), int(q[5])))
a = Rhino.DocObjects.ObjectAttributes(); a.LayerIndex = sc.doc.Layers.FindByFullPath(top + "::tie_points", -1)
a.Name = "MS_v2 tie points"
sc.doc.Objects.AddPointCloud(pc, a)

# photo-based positions of the control points
n = 0
for line in open(D + "ms_points.csv"):
    lab, x, y, z = line.strip().split(",")
    p = (float(x) * 1000, float(y) * 1000, float(z) * 1000)
    g = rs.AddPoint(p); d = rs.AddTextDot("MS " + lab.split()[-1], p)
    for o in (g, d):
        rs.ObjectLayer(o, top + "::photo_points"); rs.ObjectName(o, "MS_v2 " + lab)
    n += 1

# camera positions
k = 0
for line in open(D + "ms_cameras.csv"):
    lab, x, y, z = line.strip().split(",")
    g = rs.AddPoint((float(x) * 1000, float(y) * 1000, float(z) * 1000))
    rs.ObjectLayer(g, top + "::cameras"); rs.ObjectName(g, "MS_v2 cam " + lab)
    k += 1
sc.doc.Views.Redraw()
print("added", pc.Count, "tie points,", n, "photo points,", k, "cameras")
