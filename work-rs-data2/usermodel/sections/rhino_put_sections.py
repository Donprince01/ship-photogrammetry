import Rhino, System, scriptcontext as sc, rhinoscriptsyntax as rs
import System.Drawing as SD
TXT = r"C:\Projects\Turva-Photogrammetry\work-rs-data2\usermodel\sections\sections.txt"
ROOT = "Your model sections (Claude)"
COLS = {'Stations': (200, 40, 40), 'Waterlines': (40, 90, 220), 'Buttocks': (30, 150, 60), 'Hull stations': (150, 0, 0), 'Hull waterlines': (0, 50, 170), 'Hull outline': (20, 20, 20)}
parent = ROOT.split("::")[0]
if not rs.IsLayer(parent): rs.AddLayer(parent)
if not rs.IsLayer(ROOT): rs.AddLayer(ROOT)
idx = {}
for fam, c in COLS.items():
    lay = ROOT + "::" + fam
    if not rs.IsLayer(lay): rs.AddLayer(lay, SD.Color.FromArgb(c[0], c[1], c[2]))
    idx[fam] = sc.doc.Layers.FindByFullPath(lay, -1)
old = [o for o in sc.doc.Objects if o.Attributes.LayerIndex in idx.values()]
for o in old: sc.doc.Objects.Delete(o, True)
n = 0
for line in System.IO.File.ReadAllLines(TXT):
    fam, name, closed, pts = line.split(";")
    v = [float(s) for s in pts.split(",")]
    P = [Rhino.Geometry.Point3d(v[i], v[i + 1], v[i + 2]) for i in range(0, len(v), 3)]
    if closed == "1": P.append(P[0])
    a = Rhino.DocObjects.ObjectAttributes()
    a.LayerIndex = idx[fam]; a.Name = name
    sc.doc.Objects.AddPolyline(P, a); n += 1
sc.doc.Views.Redraw()
print("removed %d old, added %d section curves on %s" % (len(old), n, ROOT))
