"""COLMAP camera poses -> RealityScan XMP pose priors.

    python tools_colmap_to_rs.py check <colmap-text-model>
        Compare with XMP files RealityScan exported into work-rs/input (same
        image names) and derive the camera-axis convention (prints residuals).
    python tools_colmap_to_rs.py write <colmap-text-model> [--locked]
        Write <image>.xmp next to every work-rs/input image that the COLMAP
        model registered, as PosePrior="initial" (or "locked"). Existing XMPs
        are replaced. Images not in the model get no XMP (RealityScan aligns
        them freely against the others).

COLMAP: x_cam = R_c X + t (x right, y down, z forward), centre C = -R_c^T t.
RealityScan XMP: Rotation (row-major 3x3) and Position (camera centre).
"""
import re
import sys
from pathlib import Path

import numpy as np

import config

INPUT = config.ROOT / "work-rs" / "input"


def quat_to_R(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_colmap(model):
    poses = {}
    pose = True
    for line in (Path(model) / "images.txt").open(encoding="utf-8"):
        if line.startswith("#"):
            continue
        if pose and line.strip():
            f = line.split(maxsplit=9)
            R = quat_to_R(*map(float, f[1:5]))
            t = np.array(list(map(float, f[5:8])))
            poses[f[9].strip().replace("\\", "/")] = (R, -R.T @ t)
        pose = not pose
    return poses


def read_xmp(path):
    s = path.read_text(encoding="utf-8")
    r = re.search(r"<xcr:Rotation>(.*?)</xcr:Rotation>", s)
    c = re.search(r"<xcr:Position>(.*?)</xcr:Position>", s)
    if not (r and c):
        return None   # image without a registered pose
    return (np.array(list(map(float, r.group(1).split()))).reshape(3, 3),
            np.array(list(map(float, c.group(1).split()))))


def umeyama(src, dst):
    """dst ~= s * M @ src + T"""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    M = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum(1).mean()
    return s, M, md - s * M @ ms


def check(model):
    col = read_colmap(model)
    pairs = []
    for x in INPUT.rglob("*.xmp"):
        name = f"{x.parent.name}/{x.stem}.jpg"   # RealityScan names it <frame>.xmp
        rs = read_xmp(x)
        if name in col and rs is not None:
            pairs.append((name, col[name], rs))
    print(f"{len(pairs)} images with both a COLMAP pose and a RealityScan XMP")
    # Per shot first: within one shot a correct convention must fit almost exactly.
    from collections import defaultdict
    groups = defaultdict(list)
    for p in pairs:
        groups[p[0].split("/")[0]].append(p)
    for shot, g in sorted(groups.items()):
        if len(g) < 5:
            continue
        cc = np.array([p[1][1] for p in g]); cr = np.array([p[2][1] for p in g])
        s_, M_, T_ = umeyama(cc, cr)
        r_ = np.linalg.norm((s_ * (M_ @ cc.T)).T + T_ - cr, axis=1)
        sp = np.linalg.norm(cr.max(0) - cr.min(0)) or 1
        A_ = np.median([p[2][0] @ M_ @ p[1][0].T for p in g], axis=0)
        print(f"  {shot:26s} n={len(g):3d} centre residual {np.median(r_) / sp:6.2%}  "
              f"A diag {np.round(np.diag(A_), 2)}")
    Cc = np.array([p[1][1] for p in pairs])
    Cr = np.array([p[2][1] for p in pairs])
    s, M, T = umeyama(Cc, Cr)
    res = np.linalg.norm((s * (M @ Cc.T)).T + T - Cr, axis=1)
    span = np.linalg.norm(Cr.max(0) - Cr.min(0))
    print(f"similarity: scale {s:.4f}; centre residual median {np.median(res):.3f} "
          f"(= {np.median(res) / span:.2%} of the camera spread)")
    # R_rs = A @ R_c @ M^T for a fixed camera-axis matrix A
    As = np.array([p[2][0] @ M @ p[1][0].T for p in pairs])
    A = np.round(np.median(As, axis=0), 3)
    err = np.median([np.degrees(np.arccos(np.clip((np.trace(A.T @ a) - 1) / 2, -1, 1))) for a in As])
    print("camera axis matrix A (R_rs = A R_colmap M^T):\n", A, f"\nmedian deviation {err:.2f} deg")


XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description xcr:Version="3" xcr:PosePrior="{prior}" xcr:Coordinates="absolute"
       xcr:CalibrationPrior="unknown" xcr:InTexturing="1" xcr:InMeshing="1"
       xmlns:xcr="http://www.capturingreality.com/ns/xcr/1.1#">
      <xcr:Rotation>{rot}</xcr:Rotation>
      <xcr:Position>{pos}</xcr:Position>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
"""


def write(model, locked=False):
    A = np.diag([1.0, 1.0, 1.0])   # confirmed by "check": RealityScan uses the COLMAP camera axes
    col = read_colmap(model)
    for old in INPUT.rglob("*.xmp"):
        old.unlink()
    n = 0
    for name, (R, C) in col.items():
        img = INPUT / name
        if not img.is_file():
            continue
        Rr = A @ R
        img.with_suffix(".xmp").write_text(XMP.format(
            prior="locked" if locked else "initial",
            rot=" ".join(f"{v:.12g}" for v in Rr.ravel()),
            pos=" ".join(f"{v:.12g}" for v in C)), encoding="utf-8")
        n += 1
    print(f"wrote {n} XMP pose priors ({'locked' if locked else 'initial'}) into {INPUT}")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2])
    elif sys.argv[1] == "write":
        write(sys.argv[2], "--locked" in sys.argv)
