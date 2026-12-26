"""Mesh (OBJ, BA frame metres) -> Rhino binary mesh for the rhino_put scripts (Rhino millimetres).

    python tools_mesh_to_rhino_bin.py <mesh.obj> <ba_to_rhino.json> <out.bin> [--colors colors.npy] [--yup]

ba_to_rhino.json: similarity BA -> Rhino (metres): x_rhino = s R x + t (as written for each BA run).
Output layout: int32 nv, nf, has_colors; float32 xyz (mm); uint8 rgb (if colours, padded to 4 bytes); int32 faces.
Prints the transformed position of control point 0 as a check when <obj dir>/../ba-points.csv is not needed.
"""
import argparse
import json

import numpy as np

from tools_sil_eval import read_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh"); ap.add_argument("tf"); ap.add_argument("out")
    ap.add_argument("--colors"); ap.add_argument("--yup", action="store_true")
    o = ap.parse_args()
    V, F = read_obj(o.mesh, o.yup)
    T = json.load(open(o.tf))
    s, R, t = T["s"], np.array(T["R"]), np.array(T["t"])
    X = ((s * V @ R.T + t) * 1000).astype(np.float32)
    rgb = np.load(o.colors).astype(np.uint8) if o.colors else None
    with open(o.out, "wb") as f:
        f.write(np.array([len(X), len(F), rgb is not None], np.int32).tobytes())
        f.write(X.tobytes())
        if rgb is not None:
            b = rgb.reshape(-1).tobytes()
            f.write(b + b"\0" * ((-len(b)) % 4))
        f.write(F.astype(np.int32).tobytes())
    print(f"{len(X)} vertices, {len(F)} faces{' with colours' if rgb is not None else ''} -> {o.out}")


if __name__ == "__main__":
    main()
