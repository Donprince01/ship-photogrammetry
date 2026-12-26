"""Drop mesh pieces (connected components) that the sparse tie points don't support, e.g. sky.
   python clean_bin.py <in.bin> <sparse.ply> <out.bin> [voxel_m=1.0] [min_support=0.3]"""
import sys, numpy as np
src, ply, dst = sys.argv[1:4]
vox = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; need = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3
a = open(src, "rb").read(); nv, nf = np.frombuffer(a, np.int32, 2)
v = np.frombuffer(a, np.float32, 3 * nv, 8).reshape(-1, 3); uv = np.frombuffer(a, np.float32, 2 * nv, 8 + 12 * nv).reshape(-1, 2)
f = np.frombuffer(a, np.int32, 3 * nf, 8 + 20 * nv).reshape(-1, 3)
b = open(ply, "rb").read(); h = b.index(b"end_header") + 10; h += 2 if b[h:h + 2] == b"\r\n" else 1
n = int([l for l in b[:h].split(b"\n") if l.startswith(b"element vertex")][0].split()[-1])
sp = np.frombuffer(b, np.dtype([("p", "<f4", 3), ("c", "u1", 3)]), n, h)["p"] * 1000      # mm
# occupied voxels, dilated by one voxel
q = np.floor(sp / (vox * 1000)).astype(np.int64)
occ = set()
for d in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).reshape(3, -1).T:
    occ.update(map(tuple, q + d))
cent = v[f].mean(1); fq = np.floor(cent / (vox * 1000)).astype(np.int64)
sup = np.fromiter((tuple(x) in occ for x in fq), bool, len(fq))
# components over welded positions
_, weld = np.unique(np.round(v, 0), axis=0, return_inverse=True); weld = weld.ravel()
fw = weld[f]; lab = np.arange(weld.max() + 1)
while True:
    m = lab[fw].min(1)
    new = lab.copy(); np.minimum.at(new, fw.ravel(), np.repeat(m, 3))
    new = new[new]
    if np.array_equal(new, lab): break
    lab = new
comp = lab[fw[:, 0]]
ids, inv, cnt = np.unique(comp, return_inverse=True, return_counts=True)
frac = np.bincount(inv, sup) / cnt
keepc = frac >= need
keep = keepc[inv]
print(f"{len(ids)} pieces; keeping {keepc.sum()} ({keep.sum()} of {nf} faces); largest dropped:",
      sorted(((int(c), round(float(r), 2)) for c, r, k in zip(cnt, frac, keepc) if not k), reverse=True)[:6])
f = f[keep]; used = np.unique(f); remap = np.full(nv, -1, np.int32); remap[used] = np.arange(len(used))
with open(dst, "wb") as o:
    np.array([len(used), len(f)], np.int32).tofile(o); v[used].tofile(o); uv[used].tofile(o); remap[f].astype(np.int32).tofile(o)
# second pass (optional 6th arg "faces"): also drop single unsupported faces, then small leftovers
if len(sys.argv) > 6 and sys.argv[6] == "faces":
    a = open(dst, "rb").read(); nv, nf = np.frombuffer(a, np.int32, 2)
    v = np.frombuffer(a, np.float32, 3 * nv, 8).reshape(-1, 3); uv = np.frombuffer(a, np.float32, 2 * nv, 8 + 12 * nv).reshape(-1, 2)
    f = np.frombuffer(a, np.int32, 3 * nf, 8 + 20 * nv).reshape(-1, 3)
    fq = np.floor(v[f].mean(1) / (vox * 1000)).astype(np.int64)
    sup = np.fromiter((tuple(x) in occ for x in fq), bool, len(fq))
    f = f[sup]; used = np.unique(f); remap = np.full(nv, -1, np.int32); remap[used] = np.arange(len(used))
    with open(dst, "wb") as o:
        np.array([len(used), len(f)], np.int32).tofile(o); v[used].tofile(o); uv[used].tofile(o); remap[f].astype(np.int32).tofile(o)
    print(f"face pass: kept {len(f)} of {nf} faces")
