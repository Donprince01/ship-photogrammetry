"""Merge the placed chunks (label ending " OK" or containing " PNP") of the per-shot project into one chunk
"MERGED" (Rhino frame, metres), markers merged by name. The source chunks stay in the project.

    python tools_ms_merge.py <project.psx>

Prints per marker: images it is clicked in (placed cameras), 3D error of its triangulated position vs the
Rhino reference (mm), and median click error (px).
"""
import sys
from pathlib import Path

import Metashape
import numpy as np


def main(psx):
    doc = Metashape.Document()
    doc.open(str(Path(psx).resolve()))
    doc.remove([c for c in doc.chunks if c.label == "MERGED"])
    keys = [c.key for c in doc.chunks if c.label.endswith(" OK") or " PNP " in c.label]
    doc.mergeChunks(chunks=keys, merge_markers=True, merge_tiepoints=True)
    ch = doc.chunks[-1]
    ch.label = "MERGED"
    doc.save()
    T = ch.transform.matrix
    print(f"MERGED: {sum(c.transform is not None for c in ch.cameras)} placed cameras from {len(keys)} chunks")
    print("marker     imgs   3D err mm (dX dY dZ)          click px")
    for m in sorted(ch.markers, key=lambda m: int(m.label.split()[-1])):
        cams = [c for c in m.projections.keys() if c.transform is not None]
        if len(cams) < 2 or m.position is None:
            print(f"{m.label:10s} {len(cams):4d}   not triangulated")
            continue
        d = ch.crs.project(T.mulp(m.position)) - m.reference.location
        px = []
        for c in cams:
            uv = c.project(m.position)
            if uv is not None:
                px.append(float(((uv[0] - m.projections[c].coord[0]) ** 2 + (uv[1] - m.projections[c].coord[1]) ** 2) ** 0.5))
        print(f"{m.label:10s} {len(cams):4d} {d.norm() * 1000:7.0f} ({d.x * 1000:6.0f} {d.y * 1000:6.0f} {d.z * 1000:6.0f})"
              f"  {np.median(px) if px else 0:6.1f}")


if __name__ == "__main__":
    main(sys.argv[1])
