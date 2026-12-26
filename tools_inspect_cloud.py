"""Inspect a tie-point PLY from an alignment run: PCA extents and three orthographic views.

    python tools_inspect_cloud.py <work>/export/turva_tiepoints.ply

Writes <ply>_views.png (top / side / front) next to the PLY and prints the
extent along each principal axis, so a mis-oriented 'up' (beam vs. height
swapped) is easy to spot.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load_ply(path):
    with open(path, encoding="ascii") as f:
        n = 0
        for line in f:
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line.strip() == "end_header":
                break
        data = np.loadtxt(f, max_rows=n)
    return data[:, :3], data[:, 3:6].astype(np.uint8)


def view(pts, cols, a, b, size=900):
    """Log-density image of the points projected on axes a (right) and b (up)."""
    lo = np.percentile(pts, 1, axis=0)
    hi = np.percentile(pts, 99, axis=0)
    span = max(hi[a] - lo[a], hi[b] - lo[b]) * 1.1
    ca, cb = (lo[a] + hi[a]) / 2, (lo[b] + hi[b]) / 2
    bins = size // 3
    h, _, _ = np.histogram2d(pts[:, b], pts[:, a], bins=bins,
                             range=[[cb - span / 2, cb + span / 2], [ca - span / 2, ca + span / 2]])
    h = np.log1p(h)
    h = (255 * h / max(h.max(), 1e-9)).astype(np.uint8)[::-1]
    img = Image.fromarray(h).resize((size, size), Image.NEAREST).convert("RGB")
    d = ImageDraw.Draw(img)
    d.text((10, size - 20), f"{span:.1f} units across", fill=(255, 200, 0))
    return img, span


def core_dimensions(pts, cell=0.5, min_points=5, slice_len=10.0):
    """Length and beam of the dense core, ignoring the sparse halo of noisy points.

    Top-view occupancy grid (cell x cell, >= min_points per cell): core length is
    the x-extent of occupied cells, beam is the median occupied width per row (x).
    Also returns the 5-95 percentile width of y per slice_len slice along x.
    """
    x, y = pts[:, 0], pts[:, 1]
    ix = np.floor((x - x.min()) / cell).astype(int)
    iy = np.floor((y - y.min()) / cell).astype(int)
    counts = np.zeros((ix.max() + 1, iy.max() + 1), dtype=int)
    np.add.at(counts, (ix, iy), 1)
    occ = counts >= min_points
    rows = np.flatnonzero(occ.any(axis=1))
    if not len(rows):
        return None
    widths = [(np.ptp(np.flatnonzero(occ[r])) + 1) * cell for r in rows]
    length = (rows.max() - rows.min() + 1) * cell
    slices = []
    for start in np.arange(x.min(), x.max(), slice_len):
        sel = (x >= start) & (x < start + slice_len)
        if sel.sum() > 50:
            lo, hi = np.percentile(y[sel], [5, 95])
            slices.append((float(start), float(hi - lo)))
    return length, float(np.median(widths)), slices


def main(path):
    path = Path(path)
    pts, cols = load_ply(path)
    core = core_dimensions(pts)
    if core:
        length, beam, slices = core
        print(f"Core (occupied 0.5 m cells, >=5 pts): length {length:.1f}, median beam {beam:.1f}, "
              f"L/B {length / beam:.2f}  (Turva: 95.9 / 17.4 = 5.51)")
        print("Width per 10 m slice (5-95%):", " ".join(f"{w:.1f}" for _, w in slices))
    c = np.median(pts, axis=0)
    _, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    local = (pts - c) @ vt.T
    lo, hi = np.percentile(local, [0.5, 99.5], axis=0)
    print(f"{len(pts)} points")
    print("Extents in file axes (x, y, z):", np.round(np.percentile(pts, 99.5, 0) - np.percentile(pts, 0.5, 0), 1))
    print("Extents along principal axes:  ", np.round(hi - lo, 1))
    views = [view(pts, cols, 0, 1)[0], view(pts, cols, 0, 2)[0], view(pts, cols, 1, 2)[0]]
    out = Image.new("RGB", (900 * 3 + 20, 940), (0, 0, 0))
    d = ImageDraw.Draw(out)
    for i, (im, title) in enumerate(zip(views, ("top: X-Y", "side: X-Z", "front: Y-Z"))):
        out.paste(im, (i * 910, 40))
        d.text((i * 910 + 10, 10), title, fill=(255, 255, 255))
    dest = path.with_name(path.stem + "_views.png")
    out.save(dest)
    print("Views:", dest)


if __name__ == "__main__":
    main(sys.argv[1])
