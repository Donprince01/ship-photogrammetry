"""Cut section curves from a mesh OBJ and write them as a DXF for Rhino.

    python tools_sections.py <mesh.obj> <out.dxf> [frame_step] [wl_step] [buttocks]

Units follow the OBJ (cc\\turva_photo_rhino_mm.obj is Rhino millimetres, Z-up).
Cuts three families of planes:
  FRAMES_X     every frame_step along X (default 2500 mm)
  WATERLINES_Z every wl_step in Z (default 1000 mm)
  BUTTOCKS_Y   at the listed Y values (default "0,3000,6000,-3000,-6000")
Each family goes on its own DXF layer as 3D polylines. Each triangle crossing a
plane gives one segment; segments that share a mesh edge are chained into polylines,
so a welded mesh gives continuous curves. Short fragments (< 5 points) are dropped.
"""
import sys
from collections import defaultdict

import numpy as np

from tools_icp import read_obj


def cut(V, F, axis, value):
    d = V[:, axis] - value
    d[d == 0] = 1e-9                       # no vertex exactly on the plane
    s = d[F] > 0
    cross = F[(s.sum(1) == 1) | (s.sum(1) == 2)]
    pts, segs = {}, []
    for tri in cross:
        keys = []
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            if (d[a] > 0) != (d[b] > 0):
                k = (a, b) if a < b else (b, a)
                if k not in pts:
                    t = d[a] / (d[a] - d[b])
                    pts[k] = V[a] + t * (V[b] - V[a])
                keys.append(k)
        if len(keys) == 2:
            segs.append(tuple(keys))
    adj = defaultdict(list)
    for i, (a, b) in enumerate(segs):
        adj[a].append(i)
        adj[b].append(i)
    used, chains = set(), []
    for start in range(len(segs)):
        if start in used:
            continue
        used.add(start)
        chain = list(segs[start])
        for end in (1, 0):                 # grow forward, then backward
            while True:
                tip = chain[-1] if end else chain[0]
                nxt = [i for i in adj[tip] if i not in used]
                if not nxt:
                    break
                used.add(nxt[0])
                a, b = segs[nxt[0]]
                new = b if a == tip else a
                chain.append(new) if end else chain.insert(0, new)
        chains.append(np.array([pts[k] for k in chain]))
    return chains


def dxf(path, layers):
    out = ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009", "9", "$INSUNITS", "70", "4",
           "0", "ENDSEC", "0", "SECTION", "2", "TABLES", "0", "TABLE", "2", "LAYER", "70", str(len(layers))]
    colors = [1, 3, 5, 6, 4]
    for i, name in enumerate(layers):
        out += ["0", "LAYER", "2", name, "70", "0", "62", str(colors[i % 5]), "6", "CONTINUOUS"]
    out += ["0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]
    for name, chains in layers.items():
        for c in chains:
            closed = len(c) > 3 and np.linalg.norm(c[0] - c[-1]) < 1e-6
            out += ["0", "POLYLINE", "8", name, "66", "1", "70", str(8 | (1 if closed else 0))]
            for x, y, z in (c[:-1] if closed else c):
                out += ["0", "VERTEX", "8", name, "10", f"{x:.2f}", "20", f"{y:.2f}", "30", f"{z:.2f}", "70", "32"]
            out += ["0", "SEQEND", "8", name]
    out += ["0", "ENDSEC", "0", "EOF"]
    with open(path, "w", encoding="ascii") as f:
        f.write("\n".join(out) + "\n")


def main(mesh, out, frame_step=2500, wl_step=1000, buttocks="0,3000,6000,-3000,-6000"):
    V, F = read_obj(mesh)
    lo, hi = V.min(0), V.max(0)
    fams = {
        "FRAMES_X": (0, np.arange(np.ceil(lo[0] / float(frame_step)) * float(frame_step), hi[0], float(frame_step))),
        "WATERLINES_Z": (2, np.arange(np.ceil(lo[2] / float(wl_step)) * float(wl_step), hi[2], float(wl_step))),
        "BUTTOCKS_Y": (1, np.array([float(b) for b in buttocks.split(",")])),
    }
    layers = {}
    for name, (axis, values) in fams.items():
        chains = []
        for v in values:
            chains += [c for c in cut(V, F, axis, v) if len(c) >= 5]
        layers[name] = chains
        print(f"{name}: {len(values)} planes, {len(chains)} polylines")
    dxf(out, layers)
    print("->", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
