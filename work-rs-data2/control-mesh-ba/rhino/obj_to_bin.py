"""Textured OBJ (metres) -> mesh.bin for the Rhino listener: unwelded by (v, vt), mm, float32/int32.
   python obj_to_bin.py <obj> <out dir> <texture name> [bin name] [yup]
   yup: the OBJ is Y-up (RealityScan export), Rhino = (x, -z, y)"""
import sys, shutil, numpy as np
from pathlib import Path
obj, out, tex = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
V, T, F = [], [], []
mtl_tex = None
for l in open(obj, encoding="utf-8"):
    if l.startswith("v "): V.append(l.split()[1:4])
    elif l.startswith("vt "): T.append(l.split()[1:3])
    elif l.startswith("f "):
        F.append([c.split("/")[:2] for c in l.split()[1:4]])
V = np.array(V, np.float64) * 1000
if len(sys.argv) > 5 and sys.argv[5] == "yup": V = np.c_[V[:, 0], -V[:, 2], V[:, 1]]
T = np.array(T, np.float32) if T else np.zeros((1, 2), np.float32)
F = np.array(F, np.int64) - 1                      # (n,3,2) v,vt
pairs = F.reshape(-1, 2)
u, inv = np.unique(pairs, axis=0, return_inverse=True)
verts = V[u[:, 0]].astype(np.float32); uv = T[u[:, 1]].astype(np.float32)
faces = inv.reshape(-1, 3).astype(np.int32)
with open(out / (sys.argv[4] if len(sys.argv) > 4 else "mesh.bin"), "wb") as f:
    np.array([len(verts), len(faces)], np.int32).tofile(f)
    verts.tofile(f); uv.tofile(f); faces.tofile(f)
for l in open(obj.with_suffix(".mtl"), encoding="utf-8"):
    if l.strip().startswith("map_Kd"): mtl_tex = obj.parent / l.split(None, 1)[1].strip()
shutil.copyfile(mtl_tex, out / tex)
print(len(verts), "vertices", len(faces), "faces; texture", out / tex)
