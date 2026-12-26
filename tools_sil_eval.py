"""Silhouette check of a mesh against the ship masks (SAM) of a BA run.

    python tools_sil_eval.py <ba-dir> <mesh.obj> <out.csv> [--yup] [--names list.txt] [--max-side 960] [--samples 12000000]

Cameras: <ba-dir>/realityscan/input (COLMAP text, PINHOLE, undistorted <ba-dir>/dense/images).
Masks:   <ba-dir>/fusion-masks-orig/<image>.png (ship = white, no deck blockers).
The mesh (BA frame, Z up; --yup for a RealityScan OBJ, BA = x, -z, y) is splatted as dense surface samples with a
z-buffer at reduced resolution, closed (3x3), and compared with the mask:
  iou; extra = mesh outside the mask, missing = mask not covered (both as fractions of the mask area);
  edge_px = median distance between the rendered outline and the mask outline (both ways), edge_p90_px;
  edge_m = edge_px converted to metres with the rendered depth at the outline.
Prints the medians over all images.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_cameras(ba):
    """Cameras of a BA run: list of dicts (name, R, t world->camera, w, h, fx, fy, cx, cy; COLMAP pixel convention)."""
    inp = Path(ba) / "realityscan/input"
    cams = {}
    for line in open(inp / "cameras.txt", encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if p[1] != "PINHOLE":
            raise ValueError(f"expected PINHOLE cameras, got {p[1]}")
        cams[p[0]] = (int(p[2]), int(p[3]), float(p[4]), float(p[5]), float(p[6]), float(p[7]))
    out = []
    lines = [l for l in open(inp / "images.txt", encoding="utf-8").read().splitlines() if not l.startswith("#")]
    for line in lines[0::2]:
        p = line.split(maxsplit=9)
        if len(p) < 10:
            continue
        w, h, fx, fy, cx, cy = cams[p[8]]
        out.append(dict(name=p[9].strip(), R=qvec2rot(list(map(float, p[1:5]))), t=np.array(list(map(float, p[5:8]))),
                        w=w, h=h, fx=fx, fy=fy, cx=cx, cy=cy))
    return out


def read_obj(path, yup=False):
    """Vertices and triangles of an OBJ (first three vertex indices of each face); yup: RealityScan Y-up -> BA."""
    V, F = [], []
    with open(path, "rb") as f:
        for line in f:
            if line[:2] == b"v ":
                V.append(line.split()[1:4])
            elif line[:2] == b"f ":
                F.append([int(t.split(b"/")[0]) for t in line.split()[1:4]])
    V = np.array(V, np.float64)
    if yup:
        V = np.c_[V[:, 0], -V[:, 2], V[:, 1]]
    return V, np.array(F, np.int64) - 1


def surface_samples(V, F, n, dev, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    V = torch.as_tensor(V, dtype=torch.float32, device=dev)
    F = torch.as_tensor(F, device=dev)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * torch.linalg.norm(torch.cross(b - a, c - a, dim=1), dim=1)
    cdf = torch.cumsum(area.double(), 0); cdf = (cdf / cdf[-1]).float()
    pick = torch.searchsorted(cdf, torch.rand(n, device=dev, generator=g)).clamp(max=len(F) - 1)
    u, v = torch.rand(n, device=dev, generator=g), torch.rand(n, device=dev, generator=g)
    flip = u + v > 1
    u, v = torch.where(flip, 1 - u, u), torch.where(flip, 1 - v, v)
    return a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick])


def scale_of(cam, max_side):
    return min(1.0, max_side / max(cam["w"], cam["h"]))


def render_depth(P, cam, s, dev):
    """z-buffer depth (inf = empty) of points P (torch N x 3, BA frame) at scale s."""
    R = torch.as_tensor(cam["R"], dtype=torch.float32, device=dev)
    t = torch.as_tensor(cam["t"], dtype=torch.float32, device=dev)
    X = P @ R.T + t
    z = X[:, 2]
    W, H = max(1, round(cam["w"] * s)), max(1, round(cam["h"] * s))
    ok = z > 0.05
    zs = torch.where(ok, z, torch.ones_like(z))
    u = (cam["fx"] * X[:, 0] / zs + cam["cx"]) * s
    v = (cam["fy"] * X[:, 1] / zs + cam["cy"]) * s
    iu, iv = torch.floor(u).long(), torch.floor(v).long()
    ok &= (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
    depth = torch.full((H * W,), float("inf"), device=dev)
    depth.scatter_reduce_(0, (iv * W + iu)[ok], z[ok], reduce="amin")
    return depth.view(H, W)


def close3(b):
    x = b.float()[None, None]
    x = Fn.max_pool2d(Fn.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    x = -Fn.max_pool2d(Fn.pad(-x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    return x[0, 0] > 0.5


def outline(b):
    """Boundary pixels of a bool image (the image frame itself is not a boundary)."""
    x = b.astype(np.uint8)
    er = cv2.erode(x, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE)
    return (x > 0) & (er == 0)


def compare(S, M, depth, f_px):
    """Metrics of rendered silhouette S against mask M (bool numpy)."""
    inter, union, area = (S & M).sum(), (S | M).sum(), max(M.sum(), 1)
    r = dict(iou=inter / max(union, 1), extra=(S & ~M).sum() / area, missing=(M & ~S).sum() / area)
    Sb, Mb = outline(S), outline(M)
    if Sb.sum() < 5 or Mb.sum() < 5:
        return r | dict(edge_px=np.nan, edge_p90_px=np.nan, edge_m=np.nan)
    dM = cv2.distanceTransform(np.where(Mb, 0, 255).astype(np.uint8), cv2.DIST_L2, 3)
    dS = cv2.distanceTransform(np.where(Sb, 0, 255).astype(np.uint8), cv2.DIST_L2, 3)
    d = np.r_[dM[Sb], dS[Mb]]
    dep = depth[np.isfinite(depth)]
    m_per_px = np.median(dep) / f_px if len(dep) else np.nan
    e = 0.5 * (np.median(dM[Sb]) + np.median(dS[Mb]))
    return r | dict(edge_px=e, edge_p90_px=np.percentile(d, 90), edge_m=e * m_per_px)


ERODE = {}      # name -> px (and "*" default): shrink the grown masks back to the photo edge (--erode-file / --erode)


def load_mask(ba, name, W, H):
    m = cv2.imread(str(Path(ba) / "fusion-masks-orig" / (name + ".png")), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    e = ERODE.get(name, ERODE.get("*", 0.0))
    if e > 0:
        m = np.where(cv2.distanceTransform((m >= 128).astype(np.uint8), cv2.DIST_L2, 5) > e, 255, 0).astype(np.uint8)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA) > 127


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ba"); ap.add_argument("mesh"); ap.add_argument("out")
    ap.add_argument("--yup", action="store_true"); ap.add_argument("--names")
    ap.add_argument("--max-side", type=float, default=960); ap.add_argument("--samples", type=float, default=12e6)
    ap.add_argument("--zmin", type=float, help="drop faces below this height (waterline), metres")
    ap.add_argument("--every", type=int, default=1, help="use every n-th camera")
    ap.add_argument("--erode", type=float, default=0.0, help="shrink every mask by this many full-res px")
    ap.add_argument("--erode-file", help="per-photo mask growth to undo (name<TAB>offset px, from mask_edge2.py)")
    o = ap.parse_args()
    ERODE["*"] = o.erode
    if o.erode_file:
        for l in open(o.erode_file, encoding="utf-8"):
            f_ = l.rstrip("\n").split("\t")
            if len(f_) >= 2:
                ERODE[f_[0]] = float(np.clip(-float(f_[1]), 0.0, 6.0))
    dev = "cuda"
    cams = read_cameras(o.ba)
    if o.names:
        keep = set(Path(o.names).read_text(encoding="utf-8").split())
        cams = [c for c in cams if c["name"] in keep]
    cams = cams[::o.every]
    V, F = read_obj(o.mesh, o.yup)
    if o.zmin is not None:
        F = F[V[F].mean(1)[:, 2] >= o.zmin]
    P = surface_samples(V, F, int(o.samples), dev)
    print(f"{len(V)} vertices, {len(F)} faces, {len(P)} samples, {len(cams)} cameras", flush=True)
    rows = []
    for cam in cams:
        s = scale_of(cam, o.max_side)
        depth = render_depth(P, cam, s, dev)
        S = close3(torch.isfinite(depth)).cpu().numpy()
        M = load_mask(o.ba, cam["name"], S.shape[1], S.shape[0])
        if M is None or M.sum() < 50:
            continue
        r = compare(S, M, depth.cpu().numpy(), cam["fx"] * s)
        rows.append(dict(image=cam["name"], **{k: round(float(v), 4) for k, v in r.items()}))
    with open(o.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    a = {k: np.array([r[k] for r in rows], float) for k in rows[0] if k != "image"}
    print(f"{len(rows)} images | IoU median {np.nanmedian(a['iou']):.3f} | extra {np.nanmedian(a['extra']):.3f} "
          f"| missing {np.nanmedian(a['missing']):.3f} | outline {np.nanmedian(a['edge_px']):.2f} px "
          f"(p90 of images {np.nanpercentile(a['edge_px'], 90):.2f}), {np.nanmedian(a['edge_m']) * 100:.1f} cm", flush=True)


if __name__ == "__main__":
    main()
