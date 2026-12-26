"""Move a RealityScan mesh from one BA run's frame into another's (for depth buffering, e.g. tools_blocker.py).

    python tools_mesh_to_ba_frame.py <mesh.obj> <src ba-points.csv> <dst ba-points.csv> <out.bin>

Similarity transform (Umeyama, robust) fitted on the control points both runs share. The OBJ is RealityScan
Y-up (BA = x, -z, y). Output: the mesh_high.bin layout tools_blocker.py reads (int32 nv, nf; float32 xyz in mm;
float32 uv (zeros); int32 faces), in the destination BA frame.
"""
import csv, sys
import numpy as np
from tools_flatten_planes import load_obj


def umeyama(A, B):
    ma, mb = A.mean(0), B.mean(0); a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def main(obj, src, dst, out):
    rd = lambda p: {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(p, encoding="utf-8"))}
    Ps, Pd = rd(src), rd(dst); common = sorted(set(Ps) & set(Pd))
    A = np.array([Ps[k] for k in common]); B = np.array([Pd[k] for k in common])
    keep = np.ones(len(A), bool)
    for _ in range(3):
        s, R, t = umeyama(A[keep], B[keep]); r = np.linalg.norm(A @ R.T * s + t - B, axis=1)
        keep = r < max(3 * np.median(r), 0.05)
    print(f"{len(common)} common points, {keep.sum()} used; scale {s:.5f}, rotation {np.degrees(np.arccos(np.clip((np.trace(R)-1)/2,-1,1))):.2f} deg, "
          f"shift {np.linalg.norm(t):.2f} m, residual median {np.median(r[keep])*1000:.0f} mm")
    _, V, F, _ = load_obj(obj)
    X = np.c_[V[:, 0], -V[:, 2], V[:, 1]] @ R.T * s + t
    with open(out, "wb") as f:
        f.write(np.array([len(X), len(F)], np.int32).tobytes()); f.write((X * 1000).astype(np.float32).tobytes())
        f.write(np.zeros((len(X), 2), np.float32).tobytes()); f.write(F.astype(np.int32).tobytes())
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:5])
