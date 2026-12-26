"""Clean a Rhino OBJ export for CloudCompare: faces only, metres, Z-up.

    python tools_rhino_obj.py <rhino.obj> <out.obj>

Rhino's OBJ export here is in millimetres with "Y up" and also carries the NURBS
curves (cstype/curv) whose control points spread far beyond the ship. This keeps
only the mesh faces and the vertices they use, scales mm -> m and turns Y-up back
into Rhino's Z-up: (x, y, z)_obj -> (x, -z, y). Materials (usemtl) are kept.
"""
import sys
from pathlib import Path

import numpy as np


def main(src, dst):
    V, faces = [], []          # faces: (material, [vertex indices])
    mat = None
    with open(src, encoding="utf-8", errors="replace") as f:
        for l in f:
            if l.startswith("v "):
                V.append(l.split()[1:4])
            elif l.startswith("usemtl"):
                mat = l.split()[1]
            elif l.startswith("f "):
                idx = [int(t.split("/")[0]) for t in l.split()[1:]]
                faces.append((mat, [i - 1 if i > 0 else len(V) + i for i in idx]))
    V = np.array(V, float) / 1000.0
    V = np.c_[V[:, 0], -V[:, 2], V[:, 1]]
    used = sorted({i for _, f in faces for i in f})
    new = {o: n + 1 for n, o in enumerate(used)}
    with open(dst, "w", encoding="utf-8") as out:
        out.write(f"# cleaned from {Path(src).name}: metres, Z-up\nmtllib {Path(src).with_suffix('.mtl').name}\n")
        out.writelines(f"v {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in V[used])
        last = None
        for m, f in faces:
            if m != last:
                out.write(f"usemtl {m}\n")
                last = m
            out.write("f " + " ".join(str(new[i]) for i in f) + "\n")
    p = V[used]
    print(f"{len(used)} vertices, {len(faces)} faces; min {p.min(0).round(2)} max {p.max(0).round(2)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
