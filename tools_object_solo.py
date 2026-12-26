"""An object mesh on its own: photo texture from the cameras corrected at the object, on its own new Rhino layer (2026-12-24).

For looking at an object run or a RealityScan object without pasting it into the ship first.
usage (PYTHONPATH=.): python tools_object_solo.py <object> <mesh.obj in the object folder> --layer "ShipSDF::dreggen_rs3_photo_texture"
    --name "..." [--align align4.json] [--masks masks_parts4] [--texel 0.01] [--cell 0.04] [--gpu-frac 0.25] [--no-send]
writes <mesh>_straight.obj and <mesh>_colors.npy next to the mesh (the run's bend taken out, as tools_object_paste.py does), the
texture in <run>/rhino/<prefix>*, and sends the layer to Rhino (tools_shipsdf_tex_rhino.py)."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import tools_shipsdf as T
from tools_sil_eval import read_obj

ROOT = Path("work-rs-data2/objects")


def straighten(f, run):
    """<f>_straight.obj: the run's bend taken out; grey <f>_colors.npy"""
    V, F = read_obj(str(f)); V, F = np.asarray(V, np.float64), np.asarray(F, np.int64); b = torch.load(run / "model.pt", map_location="cpu", weights_only=False)["model"].get("bend", torch.zeros(3)).double().numpy()
    x = (V[:, 0] - float(T.CENTER[0])) / T.SCALE; off = (b[0] + b[1] * x + b[2] * x * x) * T.SCALE; S = V.copy(); S[:, 1] -= off
    T.write_obj(f.with_name(f.stem + "_straight.obj"), S, F)
    if not f.with_name(f.stem + "_colors.npy").is_file():
        np.save(f.with_name(f.stem + "_colors.npy"), np.full((len(V), 3), 160, np.uint8))
    print(f"{f}: {len(V)} vertices, {len(F)} faces; bend taken out ({100 * off.min():.1f} to {100 * off.max():.1f} cm)", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("object"); ap.add_argument("mesh"); ap.add_argument("--run", default="work-rs-data2/shipsdf/run31")
    ap.add_argument("--layer", required=True); ap.add_argument("--name", required=True); ap.add_argument("--align", default="align4.json"); ap.add_argument("--masks", default="masks_parts4")
    ap.add_argument("--texel", type=float, default=0.01); ap.add_argument("--cell", type=float, default=0.04); ap.add_argument("--gpu-frac", type=float, default=0.25); ap.add_argument("--no-send", action="store_true"); ap.add_argument("--ba", default="work-rs-data2/control-mesh-ba12"); ap.add_argument("--trust")
    o = ap.parse_args(); f, run = ROOT / o.object / o.mesh, Path(o.run); straighten(f, run)
    pre = f"{o.object}_{f.parent.name}_solo_{time.strftime('%Y%m%d_%H%M')}"
    subprocess.run([sys.executable, "tools_shipsdf_texture.py", o.ba, str(run), "--mesh-file", str(f), "--object", o.object, "--object-align", o.align, "--object-masks", o.masks,
                    "--texel", str(o.texel), "--erode", "1", "--cell", str(o.cell), "--wpow", "4", "--page", "4096", "--gpu-frac", str(o.gpu_frac), "--prefix", pre] + (["--trust", o.trust] if o.trust else []), check=True)
    subprocess.run([sys.executable, "tools_shipsdf_tex_rhino.py", str(run), pre, "--layer", o.layer, "--name", o.name] + (["--no-send"] if o.no_send else []), check=True)
    print("texture prefix", pre)


if __name__ == "__main__":
    main()
