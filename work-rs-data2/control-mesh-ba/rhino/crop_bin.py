"""Keep faces whose 3 corners lie in the ship box (mm). python crop_bin.py <in.bin> <out.bin>"""
import sys, numpy as np
a = open(sys.argv[1], "rb").read(); nv, nf = np.frombuffer(a, np.int32, 2)
v = np.frombuffer(a, np.float32, 3 * nv, 8).reshape(-1, 3); uv = np.frombuffer(a, np.float32, 2 * nv, 8 + 12 * nv).reshape(-1, 2)
f = np.frombuffer(a, np.int32, 3 * nf, 8 + 20 * nv).reshape(-1, 3)
lo, hi = np.array([-15e3, -20e3, -8e3]), np.array([125e3, 20e3, 45e3])
inb = np.all((v >= lo) & (v <= hi), axis=1)
f = f[inb[f].all(1)]
used = np.unique(f); remap = np.full(nv, -1, np.int32); remap[used] = np.arange(len(used))
with open(sys.argv[2], "wb") as o:
    np.array([len(used), len(f)], np.int32).tofile(o); v[used].tofile(o); uv[used].tofile(o); remap[f].astype(np.int32).tofile(o)
print(len(used), "vertices", len(f), "faces kept of", nf)
