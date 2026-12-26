"""Ground control points for one RealityScan component, taken from the Rhino hull.

    python tools_gcp_from_hull.py <piece.obj> <unwarped_mm.obj> <hull_m.obj> <xmp-dir> <out-dir> [max_dist_mm] [bin_mm] [width] [height]

piece.obj      the component's mesh in RealityScan's component frame (as exported)
unwarped_mm    the same mesh (same vertex order) moved into the Rhino frame and
               unbent against the hull (tools_unwarp.py)
hull_m.obj     Rhino model in metres (cc/turva_hull_rhino.obj)
xmp-dir        the component's cameras (-exportXMPForSelectedComponent), component frame

Candidates are piece vertices whose unwarped position lies within max_dist_mm
(default 100) of the hull surface. One candidate per bin_mm (default 6000) cell along
the ship, per side (port / starboard / top), the closest to the hull wins. Its ground
truth is the nearest hull point (Rhino frame, metres). Its image measurements come from
projecting the piece vertex with each camera (RealityScan brown3 model, normalised by
the longer image side, COLMAP axes); kept when in front, inside the image and the
surface faces the camera.

Writes out-dir/measurements.csv (image,point,x,y), out-dir/gcp.csv (point,x,y,z metres)
and out-dir/gcp_info.json.
"""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_icp import read_obj, sample_surface


def read_cam(path):
    t = path.read_text(encoding="utf-8")
    g = lambda k: re.search(k + r'="([^"]*)"', t)
    r_ = re.search(r"<xcr:Rotation>(.*?)<", t)
    c_ = re.search(r"<xcr:Position>(.*?)<", t)
    if not (r_ and c_):
        return None
    d_ = re.search(r"<xcr:DistortionCoeficients>(.*?)<", t)
    return {
        "R": np.array(list(map(float, r_.group(1).split()))).reshape(3, 3),
        "C": np.array(list(map(float, c_.group(1).split()))),
        "f": float(g("xcr:FocalLength35mm").group(1)) / 36.0,
        "pp": (float(g("xcr:PrincipalPointU").group(1)), float(g("xcr:PrincipalPointV").group(1))),
        "k": [float(x) for x in d_.group(1).split()][:3] if d_ else [0, 0, 0],
    }


def project(cam, X, w, h):
    Xc = (cam["R"] @ (X - cam["C"]).T).T
    z = Xc[:, 2]
    x, y = Xc[:, 0] / z, Xc[:, 1] / z
    r2 = x * x + y * y
    k1, k2, k3 = cam["k"]
    d = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    s = max(w, h)
    u = w / 2 + (cam["f"] * x * d + cam["pp"][0]) * s
    v = h / 2 + (cam["f"] * y * d + cam["pp"][1]) * s
    return u, v, z


def vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for i in range(3):
        np.add.at(vn, F[:, i], n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def main(piece, unwarped, hull, xmp_dir, out_dir, max_dist=100.0, bin_mm=6000.0, w=1920, h=1080):
    max_dist, bin_mm, w, h = float(max_dist), float(bin_mm), int(w), int(h)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    P, F = read_obj(piece)                       # component frame
    U, _ = read_obj(unwarped)                    # Rhino mm, same order
    rv, rf = read_obj(hull)
    ref = sample_surface(rv * 1000, rf, 3_000_000, np.random.default_rng(0)).astype(np.float32)
    idx = cv2.flann_Index(ref, dict(algorithm=1, trees=4))
    nn, d2 = idx.knnSearch(U.astype(np.float32), 1, params=dict(checks=64))
    dist = np.sqrt(d2[:, 0])
    cand = np.nonzero(dist < max_dist)[0]
    print(f"{len(cand)} of {len(U)} vertices lie within {max_dist:.0f} mm of the hull after unwarping")
    side = np.where(U[cand, 2] > 14000, 2, np.where(U[cand, 1] > 0, 1, 0))   # top / port / starboard
    cell = (U[cand, 0] // bin_mm).astype(int)
    best = {}
    for i, key in zip(cand, zip(cell, side)):
        if key not in best or dist[i] < dist[best[key]]:
            best[key] = i
    chosen = sorted(best.values(), key=lambda i: U[i, 0])
    normals = vertex_normals(P, F)
    cams = {x.stem: read_cam(x) for x in Path(xmp_dir).rglob("*.xmp")}
    cams = {k: v for k, v in cams.items() if v is not None}
    rows, gcp, info = [], [], {}
    for n, i in enumerate(chosen):
        name = f"gcp{n:02d}"
        truth = ref[nn[i, 0]].astype(float) / 1000.0           # metres, Rhino frame
        seen = 0
        for stem, cam in cams.items():
            u, v, z = project(cam, P[i:i + 1], w, h)
            facing = normals[i] @ (cam["C"] - P[i]) > 0
            if z[0] > 0 and facing and 5 < u[0] < w - 5 and 5 < v[0] < h - 5:
                rows.append(f"{stem}.jpg,{name},{u[0]:.2f},{v[0]:.2f}\n")
                seen += 1
        if seen >= 3:
            gcp.append(f"{name},{truth[0]:.4f},{truth[1]:.4f},{truth[2]:.4f}\n")
            info[name] = {"vertex": int(i), "truth_m": truth.round(4).tolist(),
                          "dist_after_unwarp_mm": round(float(dist[i]), 1), "images": seen}
        else:
            rows = [r for r in rows if f",{name}," not in r]
    (out / "measurements.csv").write_text("".join(rows), encoding="utf-8")
    (out / "gcp.csv").write_text("".join(gcp), encoding="utf-8")
    (out / "gcp_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    xs = [v["truth_m"][0] for v in info.values()]
    print(f"{len(gcp)} control points (seen in >= 3 images), {len(rows)} measurements; "
          f"along the ship {min(xs):.0f}..{max(xs):.0f} m")


if __name__ == "__main__":
    main(*sys.argv[1:])
