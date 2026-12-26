"""Build a mesh from the MERGED chunk (depth maps + mesh, vertex colours) and export it as OBJ in the Rhino frame (metres).

    python tools_ms_mesh_v2.py <project.psx> <out.obj> [downscale=4]
"""
import sys
from pathlib import Path

import Metashape


def main(psx, out, downscale=4):
    doc = Metashape.Document()
    doc.open(str(Path(psx).resolve()))
    ch = [c for c in doc.chunks if c.label == "MERGED"][0]
    # keep the reconstruction to the ship: region box around the Rhino points (X -5..105, Y -13..13, Z -3..42 m)
    T = ch.transform.matrix
    lo, hi = Metashape.Vector([-5, -13, -3]), Metashape.Vector([105, 13, 42])
    c_w = (lo + hi) / 2
    inv = T.inv()
    ch.region.center = inv.mulp(ch.crs.unproject(c_w))
    s = T.scale()
    ch.region.size = Metashape.Vector([(hi.x - lo.x) / s, (hi.y - lo.y) / s, (hi.z - lo.z) / s])
    R = Metashape.Matrix([[T[0, 0], T[0, 1], T[0, 2]], [T[1, 0], T[1, 1], T[1, 2]], [T[2, 0], T[2, 1], T[2, 2]]]) * (1 / s)
    ch.region.rot = R.t()
    doc.save()
    ch.buildDepthMaps(downscale=int(downscale), filter_mode=Metashape.MildFiltering)
    doc.save()
    ch.buildModel(source_data=Metashape.DepthMapsData, surface_type=Metashape.Arbitrary,
                  face_count=Metashape.HighFaceCount, vertex_colors=True)
    doc.save()
    ch.exportModel(str(Path(out).resolve()), format=Metashape.ModelFormatOBJ, crs=ch.crs, save_texture=False,
                   save_colors=True, save_normals=True)
    print("[mesh] faces:", len(ch.model.faces), "->", out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
