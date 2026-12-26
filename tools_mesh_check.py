"""Quick check of an exported OBJ mesh: counts, dimensions and density views.

    python tools_mesh_check.py <mesh.obj>

Writes <mesh>_views.png (top / side / front of the vertices) next to the OBJ.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tools_inspect_cloud import view


def main(path):
    path = Path(path)
    verts, faces, mtl = [], 0, []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                verts.append(line.split()[1:4])
            elif line.startswith("f "):
                faces += 1
            elif line.startswith("mtllib"):
                mtl.append(line.strip())
    v = np.asarray(verts, dtype=np.float64)
    lo, hi = np.percentile(v, [0.5, 99.5], axis=0)
    print(f"{len(v)} vertices, {faces} faces, {mtl}")
    print(f"Extent (0.5-99.5%): L {hi[0] - lo[0]:.1f}  B {hi[1] - lo[1]:.1f}  H {hi[2] - lo[2]:.1f} m")
    out = Image.new("RGB", (900 * 3 + 20, 940))
    d = ImageDraw.Draw(out)
    for i, (a, b, title) in enumerate(((0, 1, "top: X-Y"), (0, 2, "side: X-Z"), (1, 2, "front: Y-Z"))):
        out.paste(view(v, None, a, b)[0], (i * 910, 40))
        d.text((i * 910 + 10, 10), title, fill=(255, 255, 255))
    dest = path.with_name(path.stem + "_views.png")
    out.save(dest)
    print("Views:", dest)


if __name__ == "__main__":
    main(sys.argv[1])
