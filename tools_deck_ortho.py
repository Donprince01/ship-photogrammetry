"""Orthophoto patch of a flat deck, textured straight from frames with known cameras.

    python tools_deck_ortho.py <xmp-dir> <out-dir> <name> <x_min_m> <x_max_m> [frame-prefix] [px_m]

Deck plane and footprint from the Rhino hull, as in tools_snap_deck.py. Every
footprint cell (px_m, default 0.02 m) is projected into each frame whose name starts
with frame-prefix (default pohjantahden_full); the cell's colour is the median over
the frames that see it (all of them see the deck from above). Writes
out-dir/<name>_mm.obj (grid mesh on the plane + 5 mm, mm, Rhino frame), <name>.mtl
and <name>.png. Frame sizes: 1280x720 for pohjantahden_*, else 1920x1080.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_gcp_from_hull import read_cam, project
from tools_icp import read_obj

WORK = Path(__file__).parent / "work-rs-data2"


def deck_plane(x_min, x_max):
    H, HF = read_obj(Path(__file__).parent / "cc" / "turva_hull_rhino.obj")
    c = H[HF].mean(1)
    n = np.cross(H[HF[:, 1]] - H[HF[:, 0]], H[HF[:, 2]] - H[HF[:, 0]])
    area = np.linalg.norm(n, axis=1) / 2
    n /= 2 * area[:, None] + 1e-12
    up = (c[:, 0] > x_min) & (c[:, 0] < x_max) & (n[:, 2] > 0.98)
    hist, edges = np.histogram(c[up, 2], bins=np.arange(-5, 30, 0.1), weights=area[up])
    zd = edges[np.argmax(hist)] + 0.05
    deck = up & (np.abs(c[:, 2] - zd) < 0.3)
    return np.average(c[deck, 2], weights=area[deck]), H, HF[deck]


def main(xmp_dir, out_dir, name, x_min, x_max, prefix="pohjantahden_full", px=0.02):
    x_min, x_max, px = float(x_min), float(x_max), float(px)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    zd, H, tris = deck_plane(x_min, x_max)
    lo = H[tris].reshape(-1, 3).min(0)
    hi = H[tris].reshape(-1, 3).max(0)
    nx, ny = int((hi[0] - lo[0]) / px) + 1, int((hi[1] - lo[1]) / px) + 1
    mask = np.zeros((ny, nx), np.uint8)
    for t in tris:
        pts = np.round(np.c_[(H[t, 0] - lo[0]) / px, (hi[1] - H[t, 1]) / px]).astype(np.int32)
        cv2.fillConvexPoly(mask, pts, 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    jj, ii = np.nonzero(mask)
    X = np.c_[lo[0] + (ii + 0.5) * px, hi[1] - (jj + 0.5) * px, np.full(len(ii), zd)]
    stack = []
    for x in sorted(Path(xmp_dir).glob(f"{prefix}*.xmp")):
        st = x.stem
        img = cv2.imread(str(WORK / "input" / st.rsplit("_", 1)[0] / f"{st}.jpg"))
        h, w = img.shape[:2]
        u, v, z = project(read_cam(x), X, w, h)
        ok = (z > 0) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        col = np.full((len(X), 3), np.nan, np.float32)
        uu, vv = u[ok], v[ok]                  # bilinear sample (remap can't take >32k rows)
        x0, y0 = uu.astype(int), vv.astype(int)
        fx, fy = (uu - x0)[:, None], (vv - y0)[:, None]
        im = img.astype(np.float32)
        col[ok] = (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy)
                   + im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy)
        stack.append(col)
    med = np.nanmedian(np.stack(stack), axis=0)
    seen = ~np.isnan(med[:, 0])
    tex = np.full((ny, nx, 3), 128, np.uint8)
    tex[jj[seen], ii[seen]] = med[seen].astype(np.uint8)
    cv2.imwrite(str(out / f"{name}.png"), tex)
    print(f"deck z {zd:.3f} m, {nx}x{ny} px at {px * 100:.0f} cm, {seen.mean():.0%} of the footprint seen by {len(stack)} frames")
    # grid mesh: one quad per 0.5 m inside the footprint, uv into the full texture
    step = max(1, int(0.5 / px))
    lines = [f"mtllib {name}.mtl\nusemtl deck\n"]
    vid = {}
    verts, uvs, faces = [], [], []

    def vert(i, j):
        k = (i, j)
        if k not in vid:
            vid[k] = len(verts) + 1
            verts.append((lo[0] + i * px, hi[1] - j * px))
            uvs.append((i / nx, 1 - j / ny))
        return vid[k]

    for j in range(0, ny - step, step):
        for i in range(0, nx - step, step):
            if mask[j:j + step + 1, i:i + step + 1].mean() > 0.5:
                faces.append((vert(i, j), vert(i, j + step), vert(i + step, j + step), vert(i + step, j)))
    z_mm = (zd + 0.005) * 1000
    lines += [f"v {x * 1000:.1f} {y * 1000:.1f} {z_mm:.1f}\n" for x, y in verts]
    lines += [f"vt {a:.6f} {b:.6f}\n" for a, b in uvs]
    lines += ["f " + " ".join(f"{k}/{k}" for k in f) + "\n" for f in faces]
    (out / f"{name}_mm.obj").write_text("".join(lines), encoding="utf-8")
    (out / f"{name}.mtl").write_text(f"newmtl deck\nKd 1 1 1\nmap_Kd {name}.png\n", encoding="utf-8")
    print(f"{len(faces)} quads -> {out / (name + '_mm.obj')}")


if __name__ == "__main__":
    main(*sys.argv[1:])
