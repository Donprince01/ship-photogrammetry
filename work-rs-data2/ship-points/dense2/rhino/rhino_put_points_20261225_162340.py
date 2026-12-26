# -*- coding: ascii -*-
import System, Rhino, scriptcontext as sc
from System.Drawing import Color
doc = Rhino.RhinoDoc.ActiveDoc; full = "ShipSDF::points_details"; names = full.split("::"); parent = System.Guid.Empty; idx = -1
for k in range(len(names)):
    idx = doc.Layers.FindByFullPath("::".join(names[:k + 1]), -1)
    if idx < 0:
        l = Rhino.DocObjects.Layer(); l.Name = names[k]; l.Color = Color.FromArgb(0, 120, 200)
        if parent != System.Guid.Empty: l.ParentLayerId = parent
        idx = doc.Layers.Add(l)
    parent = doc.Layers[idx].Id
b = System.IO.File.ReadAllBytes(r"C:\Projects\Turva-Photogrammetry\work-rs-data2\ship-points\dense2\rhino\points_20261225_162340.bin"); n = b.Length // 15; pts = System.Collections.Generic.List[Rhino.Geometry.Point3d](n); cols = System.Collections.Generic.List[Color](n); f = System.BitConverter.ToSingle
for i in xrange(n):
    j = 15 * i; pts.Add(Rhino.Geometry.Point3d(f(b, j), f(b, j + 4), f(b, j + 8))); cols.Add(Color.FromArgb(b[j + 12], b[j + 13], b[j + 14]))
pc = Rhino.Geometry.PointCloud()
try: pc.AddRange(pts, cols)
except Exception:
    for i in xrange(n): pc.Add(pts[i], cols[i])
a = Rhino.DocObjects.ObjectAttributes(); a.LayerIndex = idx; a.Name = "dense checked points in the detailed areas"; g = doc.Objects.AddPointCloud(pc, a); lay = doc.Layers[idx]; lay.IsVisible = False; lay.CommitChanges() if hasattr(lay, "CommitChanges") else None; doc.Views.Redraw()
print("%d points on layer %s, visible %s, object %s" % (pc.Count, lay.FullPath, lay.IsVisible, g))
