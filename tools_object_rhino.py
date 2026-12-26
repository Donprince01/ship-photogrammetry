"""Put an object mesh (BA metres, e.g. <object>/<tag>/object_mesh.obj) into Rhino on its own new layer, in one colour.

The vertices get the run's bend taken out (as tools_object_paste.py does for _straight) and the BA12 -> Rhino transform
(mm), so the object sits where the run's own Rhino layers put it. Uses the textured-mesh template with a one-colour
texture (unique file name per call). The layer is new; nothing else in Rhino changes; never saves.

usage (PYTHONPATH=.): python tools_object_rhino.py <mesh.obj> --layer "ShipSDF::dreggen_rs1" --name "..." --rgb 220,60,40
        [--run run31] [--show]
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import tools_shipsdf as T
from tools_rhino_send import send
from tools_sil_eval import read_obj

TEMPLATE = Path("work-rs-data2/shipsdf/rhino_put_sdf_tex_template.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("--layer", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--rgb", default="220,60,40")
    ap.add_argument("--run", default="run31")
    ap.add_argument("--tf", default="work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json")
    ap.add_argument("--show", action="store_true", help="make the new layer visible")
    o = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.08)
    src = Path(o.mesh).resolve()
    V, F = read_obj(str(src))
    V, F = np.asarray(V, np.float64), np.asarray(F, np.int64)
    run = Path("work-rs-data2/shipsdf") / o.run
    ck = torch.load(run / "model.pt", map_location=T.DEV, weights_only=False)
    ck["model"].setdefault("bend", torch.zeros(3, device=T.DEV)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=T.DEV))
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(T.DEV); m.load_state_dict(ck["model"]); m.eval()
    with torch.no_grad():
        V2 = V.copy()
        V2[:, 1] -= T.bend_y(m, torch.tensor(V2[:, 0], dtype=torch.float32, device=T.DEV)).cpu().numpy()
    del m, ck
    Tm = json.load(open(o.tf))
    s_, R_, t_ = Tm["s"], np.array(Tm["R"]), np.array(Tm["t"])
    xyz = ((s_ * V2 @ R_.T + t_) * 1000).astype(np.float32)
    fn = np.cross(V2[F[:, 1]] - V2[F[:, 0]], V2[F[:, 2]] - V2[F[:, 0]])
    vn = np.zeros_like(V2)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True).clip(1e-12)
    nrm = (vn @ R_.T).astype(np.float32)
    uv = np.full((len(V2), 2), 0.5, np.float32)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    tag = src.parent.name
    out = src.parent / "rhino"; out.mkdir(exist_ok=True)
    b = out / f"{tag}_{stamp}.bin"
    with open(b, "wb") as f:
        f.write(np.array([len(xyz), len(F)], np.int32).tobytes())
        f.write(xyz.tobytes()); f.write(uv.tobytes()); f.write(nrm.tobytes()); f.write(F.astype(np.int32).tobytes())
    rgb = [int(v) for v in o.rgb.split(",")]
    tex = out / f"{tag}_colour_{stamp}.jpg"                 # unique name: Rhino caches bitmaps by file name
    cv2.imwrite(str(tex), np.full((8, 8, 3), rgb[::-1], np.uint8))
    s = TEMPLATE.read_text(encoding="utf-8")
    for key, v in {"__BIN__": str(b.resolve()), "__TEX__": str(tex.resolve()), "__PARENT__": o.layer.split("::")[0], "__LAY__": o.layer,
                   "__NAME__": o.name, "__MAT__": f"{tag}_colour_{stamp}"}.items():
        s = s.replace(key, v)
    if o.show:
        s += "\nrs.LayerVisible(LAY, True)\nsc.doc.Views.Redraw()\nprint('shown', LAY)\n"
    put = out / f"rhino_put_{tag}_{stamp}.py"
    put.write_text(s, encoding="ascii")
    lo, hi = xyz.min(0), xyz.max(0)
    print(f"{len(V)} vertices, {len(F)} faces; Rhino mm x {lo[0]:.0f}-{hi[0]:.0f} y {lo[1]:.0f}-{hi[1]:.0f} z {lo[2]:.0f}-{hi[2]:.0f}; {put}")
    print(send(s))


if __name__ == "__main__":
    main()
