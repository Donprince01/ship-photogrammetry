"""Put measured points (tools_ship_points.py) into Rhino as one coloured point cloud on its own new layer. Never saves, changes nothing else.

The points get the run's bend taken out and the ship -> Rhino transform (mm), as that run's meshes do.
usage (PYTHONPATH=.): python tools_points_rhino.py <folder with points.npz>[,folder...] --run run32 --layer "ShipSDF::points_details" --name "..." [--min-shots 1] [--show] [--no-send]"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

CODE = '''# -*- coding: ascii -*-
import System, Rhino, scriptcontext as sc
from System.Drawing import Color
doc = Rhino.RhinoDoc.ActiveDoc; full = "@LAYER@"; names = full.split("::"); parent = System.Guid.Empty; idx = -1
for k in range(len(names)):
    idx = doc.Layers.FindByFullPath("::".join(names[:k + 1]), -1)
    if idx < 0:
        l = Rhino.DocObjects.Layer(); l.Name = names[k]; l.Color = Color.FromArgb(0, 120, 200)
        if parent != System.Guid.Empty: l.ParentLayerId = parent
        idx = doc.Layers.Add(l)
    parent = doc.Layers[idx].Id
b = System.IO.File.ReadAllBytes(r"@BIN@"); n = b.Length // 15; pts = System.Collections.Generic.List[Rhino.Geometry.Point3d](n); cols = System.Collections.Generic.List[Color](n); f = System.BitConverter.ToSingle
for i in xrange(n):
    j = 15 * i; pts.Add(Rhino.Geometry.Point3d(f(b, j), f(b, j + 4), f(b, j + 8))); cols.Add(Color.FromArgb(b[j + 12], b[j + 13], b[j + 14]))
pc = Rhino.Geometry.PointCloud()
try: pc.AddRange(pts, cols)
except Exception:
    for i in xrange(n): pc.Add(pts[i], cols[i])
a = Rhino.DocObjects.ObjectAttributes(); a.LayerIndex = idx; a.Name = "@NAME@"; g = doc.Objects.AddPointCloud(pc, a); lay = doc.Layers[idx]; lay.IsVisible = @SHOW@; lay.CommitChanges() if hasattr(lay, "CommitChanges") else None; doc.Views.Redraw()
print("%d points on layer %s, visible %s, object %s" % (pc.Count, lay.FullPath, lay.IsVisible, g))
'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--run", default="run32"); ap.add_argument("--layer", required=True); ap.add_argument("--name", required=True); ap.add_argument("--min-shots", type=int, default=1); ap.add_argument("--tf", default="work-rs-data2/control-mesh-ba13/rhino/ba12_to_rhino.json"); ap.add_argument("--show", action="store_true"); ap.add_argument("--no-send", action="store_true"); o = ap.parse_args()
    XX, CC = [], []
    for f in o.folder.split(","): z = np.load(Path(f) / "points.npz"); k = z["n_sc"] >= o.min_shots; XX.append(z["X"][k]); CC.append(z["col"][k][:, ::-1])
    X, C = np.concatenate(XX).astype(np.float64), np.concatenate(CC); sd = torch.load(Path("work-rs-data2/shipsdf") / o.run / "model.pt", map_location="cpu", weights_only=False)["model"]; b = sd["bend"].double().numpy() if "bend" in sd else np.zeros(3); xn = (X[:, 0] - 52.0) / 56.0; X[:, 1] -= (b[0] + b[1] * xn + b[2] * xn * xn) * 56.0
    T = json.load(open(o.tf)); P = ((T["s"] * X @ np.array(T["R"]).T + np.array(T["t"])) * 1000).astype("<f4"); out = Path(o.folder.split(",")[0]) / "rhino"; out.mkdir(exist_ok=True); st = time.strftime("%Y%m%d_%H%M%S"); B = np.zeros(len(P), dtype=[("p", "<f4", 3), ("c", "u1", 3)]); B["p"], B["c"] = P, C; f = (out / f"points_{st}.bin").resolve(); B.tofile(f)
    code = CODE.replace("@LAYER@", o.layer).replace("@NAME@", o.name).replace("@BIN@", str(f)).replace("@SHOW@", str(o.show)); s = out / f"rhino_put_points_{st}.py"; s.write_text(code, encoding="ascii"); print(f"{len(P)} points -> {s}")
    if not o.no_send:
        from tools_rhino_send import send
        print(send(code))


if __name__ == "__main__": main()
