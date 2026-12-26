"""Render the mesh from every solved camera, for the points tool's review overlay.

    python tools_review_renders.py <ba-dir> <mesh.obj> <out-dir> [extra-points.json ...] [--only name,name]

For each camera of <ba-dir> (seed/cameras.txt + images.txt, same model as the BA) the mesh is splatted with a
z-buffer (vertices + face centres), shaded by how directly each surface faces the camera, with depth edges in
cyan and the BA control points as magenta crosses + labels. Output: <out-dir>/<image name>.png at the BA image
size (the tool scales it to the photo) and <out-dir>/index.json (image -> png, mesh, ba-dir).
OBJ is RealityScan Y-up (BA = x, -z, y); --zup for an OBJ already in the BA frame (ShipSDF).
"""
import argparse, csv, json, sys, time
from pathlib import Path

import cv2
import numpy as np

import tools_ba_cams as B
from tools_flatten_planes import load_obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ba", type=Path); ap.add_argument("obj", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("extra", nargs="*", type=Path); ap.add_argument("--only", default="")
    ap.add_argument("--splat-scale", type=float, default=0.5, help="render at this fraction of the BA size, then upscale")
    ap.add_argument("--zup", action="store_true", help="the OBJ is already in the BA frame (z up), e.g. a ShipSDF sdf_final.obj")
    o = ap.parse_args()
    o.out.mkdir(parents=True, exist_ok=True)
    X, poses = B.load(o.ba)
    for e in o.extra:
        X.update({k: np.array(v) for k, v in json.load(open(e)).items()})
    _, V, F, _ = load_obj(o.obj)
    M = np.asarray(V, dtype=np.float64).copy() if o.zup else np.c_[V[:, 0], -V[:, 2], V[:, 1]]
    A, Bv, C = M[F[:, 0]], M[F[:, 1]], M[F[:, 2]]
    fn = np.cross(Bv - A, C - A); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    vn = np.zeros_like(M)
    for k in range(3): np.add.at(vn, F[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    S = np.r_[M, (A + Bv + C) / 3, (A + Bv) / 2, (Bv + C) / 2, (C + A) / 2]
    N = np.r_[vn, fn, fn, fn, fn]
    only = {s.strip().casefold() for s in o.only.split(",") if s.strip()}
    index = json.loads((o.out / "index.json").read_text()) if (o.out / "index.json").is_file() else {}
    t0 = time.time()
    for n, (key, pose) in enumerate(sorted(poses.items())):
        if only and key not in only: continue
        R, t, (w, h, f, cx, cy, k1) = pose
        s = o.splat_scale; W, H = int(w * s), int(h * s)
        c = S @ R.T + t
        ok = c[:, 2] > 0.5
        a, b = c[ok, 0] / c[ok, 2], c[ok, 1] / c[ok, 2]; r = 1 + k1 * (a * a + b * b)
        u = ((f * a * r + cx - .5) * s).astype(np.int32); v = ((f * b * r + cy - .5) * s).astype(np.int32)
        z = c[ok, 2]
        inn = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v, z = u[inn], v[inn], z[inn]
        Cw = -R.T @ t
        sh = np.abs(np.einsum("ij,ij->i", N[ok][inn], (S[ok][inn] - Cw) / z[:, None]))
        order = np.argsort(-z)
        pix = v[order] * W + u[order]
        depth = np.full(W * H, np.inf, np.float32); shade = np.zeros(W * H, np.float32)
        depth[pix] = z[order]; shade[pix] = sh[order]
        depth, shade = depth.reshape(H, W), shade.reshape(H, W)
        hole = ~np.isfinite(depth)
        # close 1-px holes from the splatting
        dfill = cv2.erode(np.where(hole, 1e9, depth).astype(np.float32), np.ones((3, 3), np.uint8))
        sfill = cv2.dilate(shade, np.ones((3, 3), np.uint8))
        small = hole & (dfill < 1e8)
        depth[small], shade[small] = dfill[small], sfill[small]
        hole = ~np.isfinite(depth) | (depth > 1e8)
        img = (np.clip(shade, 0, 1) ** 0.8 * 220 + 25).astype(np.uint8)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
        hole = cv2.resize(hole.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR); rgb[hole] = (60, 40, 30)
        # depth edges
        dl = np.log(np.where(np.isfinite(depth) & (depth < 1e8), depth, np.nanmax(np.where(np.isfinite(depth) & (depth < 1e8), depth, 0)) * 1.5 + 1))
        gx = np.abs(cv2.Sobel(dl.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)); gy = np.abs(cv2.Sobel(dl.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
        e8 = cv2.morphologyEx(((gx + gy) > 0.3).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        edge = cv2.resize(e8, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        rgb[edge] = (255, 255, 0)
        lw = max(1, int(round(w / 960)))
        for label, P in X.items():
            q = B.project(pose, P)
            if q is None or not (0 <= q[0] < w and 0 <= q[1] < h): continue
            x, y = int(round(q[0])), int(round(q[1]))
            cv2.drawMarker(rgb, (x, y), (255, 0, 255), cv2.MARKER_CROSS, 10 * lw, lw)
            cv2.putText(rgb, label.split()[-1], (x + 5 * lw, y - 4 * lw), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * lw, (255, 0, 255), lw)
        name = key + ".png"
        cv2.imwrite(str(o.out / name), rgb)
        index[key] = {"png": name, "mesh": str(o.obj), "ba": str(o.ba), "w": w, "h": h}
        if n % 50 == 0: print(f"{n}/{len(poses)} {key} ({time.time()-t0:.0f} s)", flush=True)
    (o.out / "index.json").write_text(json.dumps(index, indent=0))
    print(f"done, {len(index)} renders ({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()
