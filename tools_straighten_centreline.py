"""Straighten the helideck centreline in the rectified deck texture.

    python tools_straighten_centreline.py <helideck-dir> <in.png> <name>

The centreline marking (white line along the ship's centreline) is traced in the
deck image column by column (sub-pixel, aft and forward of the touchdown circle),
fitted with a quadratic, and each column is shifted vertically so the line lies
on y = 0 (row = hi_y / 0.02 - 0.5). A pure column shift keeps athwartship lines
(the tick-mark line) as they are. Writes <name>_diffuse.png, <name>.mtl and
<name>_mm.obj (copy of helideck_rect_mm.obj pointing at the new texture, so Rhino
never shows a cached texture of the same name).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_deck_ortho import deck_plane

PX = 0.02


def trace(g):
    cols, rows = [], []
    for c in list(range(280, 580, 4)) + list(range(930, 1210, 4)):
        col = g[340:460, c]
        r = int(np.argmax(col))
        if col[r] < 180 or r < 3 or r > len(col) - 4:
            continue
        w = np.clip(col[r - 3:r + 4] - np.median(col), 0, None)
        cols.append(c)
        rows.append(340 + r - 3 + (w * np.arange(7)).sum() / w.sum())
    return np.array(cols, float), np.array(rows)


def main(d, src, name):
    d = Path(d)
    img = cv2.imread(str(d / src))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    _, H, tris = deck_plane(70, 100)
    row0 = H[tris].reshape(-1, 3).max(0)[1] / PX - 0.5
    c, r = trace(g)
    p = np.polyfit(c, r, 2)
    for _ in range(2):                                   # drop outliers, refit
        keep = np.abs(np.polyval(p, c) - r) < 1.5
        p = np.polyfit(c[keep], r[keep], 2)
    res = np.polyval(p, c[keep]) - r[keep]
    print(f"centreline traced at {keep.sum()} columns, fit rms {res.std():.2f} px; "
          f"row {np.polyval(p, 300):.1f} (aft) .. {np.polyval(p, 1200):.1f} (fwd), target {row0:.1f}")
    h, w = g.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    shift = (np.polyval(p, np.arange(w)) - row0).astype(np.float32)
    out = cv2.remap(img, xs, ys + shift[None, :], cv2.INTER_LINEAR, borderValue=(128, 128, 128))
    cv2.imwrite(str(d / f"{name}_diffuse.png"), out)
    c2, r2 = trace(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(float))
    print(f"after: centreline row mean {r2.mean():.2f}, spread {r2.std():.2f} px "
          f"({r2.std() * PX * 1000:.0f} mm)")
    (d / f"{name}.mtl").write_text(f"newmtl {name}\nKd 1 1 1\nmap_Kd {name}_diffuse.png\n", encoding="utf-8")
    text = (d / "helideck_rect_mm.obj").read_text(encoding="utf-8")
    text = text.replace("mtllib helideck_rect.mtl", f"mtllib {name}.mtl").replace("usemtl deck", f"usemtl {name}")
    (d / f"{name}_mm.obj").write_text(text, encoding="utf-8")
    print("->", d / f"{name}_mm.obj")


if __name__ == "__main__":
    main(*sys.argv[1:])
