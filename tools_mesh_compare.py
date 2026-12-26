"""Render several textured meshes (ship frame, m or mm) from the same viewpoints, side by side.

    python tools_mesh_compare.py <out.png> <label>=<model.obj> [<label>=<model.obj> ...]

The texture is the *_diffuse.png next to the obj (first match). Rows: views, columns: meshes.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_deck_check import read_textured
from tools_render_match import render
from tools_sil_shot import look_at

VIEWS = {  # name: (camera, target) in metres, ship frame (x 0 stern .. 104 bow, z up)
    "bow quarter": ((118, 32, 24), (88, 0, 10)),
    "bridge front": ((120, 4, 30), (62, 0, 22)),
    "port side": ((52, 75, 14), (52, 0, 12)),
    "stern above": ((-28, 6, 38), (18, 0, 10)),
    "top": ((52, -8, 140), (52, 0, 0)),
}


def main(out, *items):
    w, h = 640, 400
    meshes = []
    for it in items:
        label, path = it.split("=", 1)
        V, T, F = read_textured(path)
        if np.abs(V).max() > 1000:
            V = V / 1000
        tex = cv2.imread(str(next(Path(path).parent.glob("*diffuse*.png"))))
        meshes.append((label, V, T, F, tex))
        print(label, len(F), "faces", flush=True)
    rows = []
    for vn, (c, tg) in VIEWS.items():
        row = []
        for label, V, T, F, tex in meshes:
            C = np.array(c, float)
            img, ids = render(V, T, F, tex, look_at(C, np.array(tg, float)), C, 1.1 * w, w, h)
            img[ids < 0] = 255
            cv2.putText(img, f"{label} - {vn}", (8, 24), 0, 0.6, (0, 0, 255), 2)
            row.append(img)
        rows.append(np.hstack(row))
    cv2.imwrite(out, np.vstack(rows))
    print("->", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
