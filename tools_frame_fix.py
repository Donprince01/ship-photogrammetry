"""Undo the per-frame image warp (rolling shutter / stabilisation) of the helicopter frames.

    python tools_frame_fix.py <xmp-dir> <truth.png> <gcp-in> <gcp-out> <shot> [<shot> ...]

truth.png: top view of the helideck on the hull's deck plane (0.02 m pixels, the
frame of tools_deck_ortho.py), with straight, symmetric markings
(helideck_straight_diffuse.png). For every frame of the shots (input/<shot>/), the
truth is drawn into the frame with its camera (xmp-dir/<stem>.xmp), and an affine
image warp is found (ECC, deck area only) that best lines the frame's deck up with
it. The warped frame is written as input/<shot with 'full' -> 'fix'>/..., with its
mask warped the same way. Control point measurements of those frames
(gcp-in/measurements.csv and gcp-in/pnp/measurements.csv) are moved with the same
warp and renamed into gcp-out (gcp.csv files copied). Prints each frame's warp as
shear / scale / rotation / shift.
"""
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_deck_ortho import WORK, deck_plane
from tools_gcp_from_hull import read_cam, project

PX = 0.02


def decompose(W):
    A = W[:, :2]
    rot = np.degrees(np.arctan2(A[1, 0], A[0, 0]))
    sx = np.hypot(A[0, 0], A[1, 0])
    shear = (A[0, 0] * A[0, 1] + A[1, 0] * A[1, 1]) / sx ** 2
    sy = np.linalg.det(A) / sx
    return f"shear {np.degrees(np.arctan(shear)):+5.1f} deg, scale {sx:.3f}/{sy:.3f}, rot {rot:+5.2f} deg, shift {W[0, 2]:+6.1f},{W[1, 2]:+6.1f} px"


def main(xmp_dir, truth, gcp_in, gcp_out, *shots):
    gcp_in, gcp_out = Path(gcp_in), Path(gcp_out)
    zd, H, tris = deck_plane(70, 100)
    lo, hi = H[tris].reshape(-1, 3).min(0), H[tris].reshape(-1, 3).max(0)
    T = cv2.imread(str(truth))
    Tg = cv2.cvtColor(T, cv2.COLOR_BGR2GRAY).astype(np.float32)
    valid = (np.abs(T.astype(int) - 128).sum(2) > 0).astype(np.uint8)
    valid = cv2.erode(valid, np.ones((25, 25), np.uint8))          # 0.5 m off the deck edge
    # truth pixel -> world: x = lo + (c + .5) px, y = hi - (r + .5) px
    corners = np.array([[0, 0], [T.shape[1], 0], [T.shape[1], T.shape[0]], [0, T.shape[0]]], np.float32)
    world = np.c_[lo[0] + (corners[:, 0] + 0.5) * PX, hi[1] - (corners[:, 1] + 0.5) * PX, np.full(4, zd)]
    warps = {}
    for shot in shots:
        new = shot.replace("_full_", "_fix_")
        (WORK / "input" / new).mkdir(exist_ok=True)
        for jpg in sorted((WORK / "input" / shot).glob("*.jpg")):
            st = jpg.stem
            cam = read_cam(Path(xmp_dir) / f"{st}.xmp")
            img = cv2.imread(str(jpg))
            h, w = img.shape[:2]
            u, v, _ = project(cam, world, w, h)
            Hm = cv2.getPerspectiveTransform(corners, np.c_[u, v].astype(np.float32))
            render = cv2.warpPerspective(Tg, Hm, (w, h))
            mask = cv2.warpPerspective(valid, Hm, (w, h), flags=cv2.INTER_NEAREST)
            fg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            Wm = np.eye(2, 3, dtype=np.float32)
            for s in (0.25, 0.5, 1.0):                               # coarse to fine
                Ws = Wm.copy()
                Ws[:, 2] *= s
                try:
                    _, Ws = cv2.findTransformECC(cv2.resize(fg, None, fx=s, fy=s), cv2.resize(render, None, fx=s, fy=s),
                                                 Ws, cv2.MOTION_AFFINE,
                                                 (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6),
                                                 cv2.resize(mask, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST), 5)
                except cv2.error as e:
                    print(st, "ECC failed at scale", s, e.msg if hasattr(e, "msg") else e)
                    break
                Wm = Ws.copy()
                Wm[:, 2] /= s
            # frame(x) ~ render(W x): the corrected frame is the frame moved by W
            cc_before = np.corrcoef(fg[mask > 0], render[mask > 0])[0, 1]
            out = cv2.warpAffine(img, Wm, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            og = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
            cc_after = np.corrcoef(og[mask > 0], render[mask > 0])[0, 1]
            print(f"{st}: {decompose(Wm)}; deck match {cc_before:.2f} -> {cc_after:.2f}")
            nst = st.replace("_full_", "_fix_")
            cv2.imwrite(str(WORK / "input" / new / f"{nst}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 97])
            m = jpg.with_name(jpg.name + ".mask.png")
            if m.exists():
                mk = cv2.imread(str(m), cv2.IMREAD_UNCHANGED)
                cv2.imwrite(str(WORK / "input" / new / f"{nst}.jpg.mask.png"),
                            cv2.warpAffine(mk, Wm, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE))
            warps[f"{st}.jpg"] = (f"{nst}.jpg", Wm)
    for sub in ("", "pnp"):
        (gcp_out / sub).mkdir(parents=True, exist_ok=True)
        shutil.copy(gcp_in / sub / "gcp.csv", gcp_out / sub / "gcp.csv")
        lines = []
        for line in (gcp_in / sub / "measurements.csv").read_text(encoding="utf-8").splitlines():
            im, pt, x, y = line.split(",")
            if im in warps:
                nm, Wm = warps[im]
                x, y = Wm @ np.array([float(x), float(y), 1.0])
                line = f"{nm},{pt},{x:.2f},{y:.2f}"
            lines.append(line)
        (gcp_out / sub / "measurements.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.save(gcp_out / "warps.npy", {k: v[1] for k, v in warps.items()}, allow_pickle=True)
    print(f"{len(warps)} frames -> {gcp_out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
