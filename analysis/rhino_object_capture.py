"""Pictures of the meshes on one or more Rhino layers as Rhino itself shows them (Rendered mode), without touching the user's
layers or views: temporary copies 500 m above the model on a temporary layer, a temporary view; all removed afterwards.

usage (PYTHONPATH=.): python analysis/rhino_object_capture.py <out prefix> <views: s,p,sa,pf,t> <layer> [layer ...] [--box x0,x1,y0,y1,z0,z1 mm]"""
import argparse

from tools_rhino_send import send

CODE = '''import Rhino, scriptcontext as sc, rhinoscriptsyntax as rs
import System.Drawing as SD
from Rhino.Geometry import Point3d, Vector3d, BoundingBox
LAYERS, VIEWS, OUT, BOX, W, H = __L__, __V__, r"__O__", __B__, __W__, __H__
DZ = 500000.0; TMPL = "ShipSDF::tmp_capture"; ids = []; view = None; li = -1
DIR = {"s": (0, -1, 0), "p": (0, 1, 0), "t": (0, 0, 1), "a": (-1, 0, 0), "sa": (-0.55, -0.75, 0.45), "sf": (0.6, -0.75, 0.35), "pa": (-0.5, 0.8, 0.45), "pf": (0.6, 0.75, 0.45)}
try:
    rs.AddLayer(TMPL, SD.Color.FromArgb(200, 200, 200)); li = sc.doc.Layers.FindByFullPath(TMPL, -1); bb = BoundingBox.Empty
    for l in LAYERS:
        for o in sc.doc.Objects.FindByLayer(sc.doc.Layers[sc.doc.Layers.FindByFullPath(l, -1)]):
            g = o.Geometry.Duplicate(); g.Translate(Vector3d(0, 0, DZ)); a = o.Attributes.Duplicate(); a.LayerIndex = li; a.Name = "tmp capture"
            ids.append(sc.doc.Objects.Add(g, a)); bb.Union(g.GetBoundingBox(True))
    if BOX: bb = BoundingBox(BOX[0], BOX[2], BOX[4] + DZ, BOX[1], BOX[3], BOX[5] + DZ)
    view = sc.doc.Views.Add("tmp capture", Rhino.Display.DefinedViewportProjection.Front, SD.Rectangle(40, 40, 1200, 700), True); vp = view.ActiveViewport
    mode = Rhino.Display.DisplayModeDescription.FindByName("Rendered"); vp.DisplayMode = mode; c = bb.Center
    for k in VIEWS:
        d = Vector3d(*DIR[k]); d.Unitize(); vp.ChangeToParallelProjection(True); vp.SetCameraLocations(c, c + d * 200000); vp.CameraUp = Vector3d(0, 1, 0) if k == "t" else Vector3d(0, 0, 1)
        vp.ZoomBoundingBox(bb); view.Redraw(); view.CaptureToBitmap(SD.Size(W, H), mode).Save(OUT + "_" + k + ".jpg", SD.Imaging.ImageFormat.Jpeg)
    print("captured", len(ids), "objects", VIEWS)
finally:
    if view is not None: view.Close()
    for g in ids: sc.doc.Objects.Delete(g, True)
    if li >= 0: sc.doc.Layers.Delete(li, True)
    sc.doc.Views.Redraw(); print("cleaned up", rs.IsLayer(TMPL))
'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("views"); ap.add_argument("layers", nargs="+"); ap.add_argument("--box"); ap.add_argument("--size", default="1700,850"); o = ap.parse_args()
    w, h = o.size.split(","); c = CODE
    for a, b in (("__L__", repr(o.layers)), ("__V__", repr(o.views.split(","))), ("__O__", o.out.replace("/", "\\")), ("__B__", repr([float(v) for v in o.box.split(",")]) if o.box else "None"), ("__W__", w), ("__H__", h)):
        c = c.replace(a, b)
    print(send(c))


if __name__ == "__main__":
    main()
