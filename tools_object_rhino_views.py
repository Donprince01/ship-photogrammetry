"""Put an object's true orthophotos (analysis/object_orthophoto.py) and its points into the open Rhino document, at their
exact place and scale, for tracing and snapping. New layers only (created hidden unless --show), nothing else changes, never
saves.

usage (PYTHONPATH=.): python tools_object_rhino_views.py <object> <orthophoto folder> --tag v3 [--show] [--no-send]
  layers: ShipSDF::<object>_<tag>_true_views (one picture per side, standing outside the object) and ShipSDF::<object>_points"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

import tools_object_masks as M
from tools_rhino_send import send

BA = Path("work-rs-data2/control-mesh-ba12")
PLACE = {"s": ("y", -13.0), "p": ("y", 13.0), "a": ("x", 15.0), "t": ("z", 19.0)}                 # where the pictures stand (BA metres)
AX = {"x": 0, "y": 1, "z": 2}
CODE = '''import Rhino, scriptcontext as sc, rhinoscriptsyntax as rs
import System.Drawing as SD
from Rhino.Geometry import Point3d, Vector3d, Plane, TextDot
PICS = __PICS__
PTS = __PTS__
LAYV, LAYP, SHOW = "__LAYV__", "__LAYP__", __SHOW__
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
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("object"); ap.add_argument("folder"); ap.add_argument("--tag", required=True)
    ap.add_argument("--show", action="store_true"); ap.add_argument("--no-send", action="store_true"); ap.add_argument("--no-points", action="store_true")
    ap.add_argument("--no-pictures", action="store_true")
    o = ap.parse_args()
    d, _ = M.load_object(o.object); f = Path(o.folder); Tm = json.load(open(BA / "rhino/ba12_to_rhino.json"))
    s, R, t = Tm["s"], np.array(Tm["R"]), np.array(Tm["t"])
    import torch
    import tools_shipsdf as T
    bend = torch.load("work-rs-data2/shipsdf/run31/model.pt", map_location="cpu", weights_only=False)["model"]["bend"]
    by = lambda x: float((bend[0] + bend[1] * (x - float(T.CENTER[0])) / T.SCALE + bend[2] * ((x - float(T.CENTER[0])) / T.SCALE) ** 2) * T.SCALE)
    rh = lambda X: 1000 * (s * R @ (np.asarray(X, float) - [0, by(X[0]), 0]) + t)                  # mm; the model's layers are straightened
    pics, pts = [], []
    if not o.no_pictures:
        for k, v in json.load(open(f / "orthophoto.json")).items():
            W, H = v["size"]; r, u, e = (np.array(v[a], float) for a in ("right", "up", "eye")); ax, val = PLACE[k]
            low = r * v["x0"] + u * (v["y1"] - H / v["ppm"]); low[AX[ax]] = val                       # lower left corner
            tex = (f / f"{o.object}_{o.tag}_true_{k}.png").resolve(); shutil.copyfile(f / f"{k}.png", tex)
            im = cv2.imread(str(tex), -1); assert im.shape[1::-1] == (W, H)
            a, b, c = rh(low), rh(low + r * W / v["ppm"]), rh(low + u * H / v["ppm"])
            pics.append((f"{o.object} {o.tag} true view {v['name']}", str(tex), a.round(3).tolist(), ((b - a) / np.linalg.norm(b - a)).tolist(),
                         ((c - a) / np.linalg.norm(c - a)).tolist(), float(np.linalg.norm(b - a)), float(np.linalg.norm(c - a))))
    if not o.no_points:
        for k, X in json.load(open(d / "crane_points_ba.json")).items():
            pts.append((k.split()[-1], *[round(float(a), 2) for a in rh(X)]))
    code = CODE
    for a, b in {"__PICS__": repr(pics), "__PTS__": repr(pts), "__LAYV__": f"ShipSDF::{o.object}_{o.tag}_true_views", "__LAYP__": f"ShipSDF::{o.object}_points",
                 "__SHOW__": str(bool(o.show))}.items():
        code = code.replace(a, b)
    out = d / f"rhino_views_{o.tag}.py"; out.write_text(code, encoding="ascii"); print("wrote", out)
    if not o.no_send:
        print(send(code))


if __name__ == "__main__":
    main()
