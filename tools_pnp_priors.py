"""Camera pose priors (RealityScan XMP) from control point measurements, by PnP.

    python tools_pnp_priors.py <gcp-dir> <out-dir> <stem-prefix> [<stem-prefix> ...]

For every image whose name starts with one of the prefixes, solves the camera pose
from gcp-dir/measurements.csv + gcp.csv (plain pinhole, principal point centred,
focal length searched per frame, RANSAC). Writes out-dir/<stem>.xmp with the pose
(Rotation = world-to-camera, Position = centre, Rhino frame metres) as an "initial"
prior and the focal length as an "initial" calibration. Frames of 1280x720 for
pohjantahden_*, else 1920x1080.

Why: a near-pure pan with little parallax (the pohjantahden helicopter shot) can be
solved as its mirror image (cameras under the water, looking up, lens bent to fit).
"""
import collections
import sys
from pathlib import Path

import cv2
import numpy as np

XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description xcr:Version="3" xcr:PosePrior="initial" xcr:Coordinates="absolute"
       xcr:DistortionModel="brown3" xcr:FocalLength35mm="{f35}" xcr:Skew="0" xcr:AspectRatio="1"
       xcr:PrincipalPointU="0" xcr:PrincipalPointV="0" xcr:CalibrationPrior="initial"
       xcr:CalibrationGroup="-1" xcr:DistortionGroup="-1" xcr:InTexturing="1" xcr:InMeshing="1"
       xmlns:xcr="http://www.capturingreality.com/ns/xcr/1.1#">
      <xcr:Rotation>{R}</xcr:Rotation>
      <xcr:Position>{C}</xcr:Position>
      <xcr:DistortionCoeficients>0 0 0 0 0 0</xcr:DistortionCoeficients>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
"""


def size(stem):
    return (1280, 720) if stem.startswith("pohjantahden") else (1920, 1080)


def solve(rows, w, h):
    X = np.array([r[0] for r in rows])
    x = np.array([[r[1], r[2]] for r in rows])
    best = None
    for f35 in np.arange(15, 200, 0.5):
        f = f35 / 36 * max(w, h)
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        ok, rv, tv, inl = cv2.solvePnPRansac(X, x, K, None, reprojectionError=max(w, h) * 0.01,
                                             iterationsCount=300)
        if not ok or inl is None or len(inl) < 6:
            continue
        rv, tv = cv2.solvePnPRefineLM(X[inl[:, 0]], x[inl[:, 0]], K, None, rv, tv)
        p, _ = cv2.projectPoints(X, rv, tv, K, None)
        err = np.median(np.linalg.norm(p[:, 0] - x, axis=1))
        if best is None or err < best[0]:
            best = (err, f35, rv, tv)
    return best


def main(gcp_dir, out_dir, *prefixes):
    gcp_dir, out = Path(gcp_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    G = {l.split(",")[0]: np.array(list(map(float, l.split(",")[1:])))
         for l in (gcp_dir / "gcp.csv").read_text(encoding="utf-8").splitlines()}
    M = collections.defaultdict(list)
    for l in (gcp_dir / "measurements.csv").read_text(encoding="utf-8").splitlines():
        im, pt, u, v = l.split(",")
        if pt in G:
            M[Path(im).stem].append((G[pt], float(u), float(v)))
    for stem in sorted(M):
        if not stem.startswith(tuple(prefixes)) or len(M[stem]) < 6:
            continue
        err, f35, rv, tv = solve(M[stem], *size(stem))
        R, _ = cv2.Rodrigues(rv)
        C = -R.T @ tv[:, 0]
        (out / f"{stem}.xmp").write_text(XMP.format(
            f35=f"{f35:.3f}", R=" ".join(f"{v:.12f}" for v in R.ravel()),
            C=" ".join(f"{v:.6f}" for v in C)), encoding="utf-8")
        print(f"{stem}: {err:.1f} px, f35 {f35:.1f}, centre {C.round(1)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
