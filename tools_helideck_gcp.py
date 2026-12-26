"""Control points from the helideck markings, for the helicopter (pohjantahden) frames.

    python tools_helideck_gcp.py <gcp-dir-in> <xmp-dir> <ortho-dir> <gcp-dir-out>

The helideck markings were found in the orthophoto that tools_deck_ortho.py made
with the locked cameras (helideck_ortho.png). In it the touchdown circle sat 1.35 m
to port and the centreline marking was turned 3.5 deg; on a bow helideck both lie on
the ship's centreline. True positions: on the hull's deck plane (z from the hull),
centreline y = 0, x along the centreline as measured; the circle's port and
starboard points at y = +-radius.

Image measurements: each marking point is taken where it appears in the uncorrected
orthophoto and projected with that frame's locked camera, i.e. where the frame shows
it. Writes gcp-dir-out/measurements.csv and gcp.csv (input set + hd* points) and
gcp-dir-out/pnp/ (the same with hd* repeated 8 times, to weight the markings when
re-solving the helicopter cameras with tools_pnp_priors.py).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_deck_ortho import deck_plane
from tools_gcp_from_hull import read_cam, project

PX = 0.02


def centring(img, lo, hi):
    """Rotation + shift that put the centreline marking on y = 0 (as in the orthophoto step)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pts = []
    for col in list(range(300, 480, 5)) + list(range(950, 1180, 5)):
        c = g[250:420, col].astype(float)
        r = int(np.argmax(c))
        if c[r] > 190:
            pts.append((col, 250 + r))
    pts = np.array(pts, float)
    a, b = np.polyfit(pts[:, 0], pts[:, 1], 1)
    cxp, cyp = (84.54 - lo[0]) / PX, (hi[1] - 1.35) / PX
    M = cv2.getRotationMatrix2D((cxp, cyp), np.degrees(np.arctan(a)), 1.0)
    M[1, 2] += hi[1] / PX - (a * cxp + b)
    return M


def crossings(g, lo, hi, dy):
    row = int(round((hi[1] - dy) / PX))
    prof = g[row - 3:row + 4].mean(0)
    return [lo[0] + c * PX for c in range(2, len(prof) - 2) if prof[c] > 170 and prof[c] == prof[c - 2:c + 3].max()]


def main(gcp_in, xmp_dir, ortho_dir, gcp_out):
    gcp_in, out, od = Path(gcp_in), Path(gcp_out), Path(ortho_dir)
    (out / "pnp").mkdir(parents=True, exist_ok=True)
    zd, H, tris = deck_plane(70, 100)
    lo, hi = H[tris].reshape(-1, 3).min(0), H[tris].reshape(-1, 3).max(0)
    raw = cv2.imread(str(od / "helideck_ortho.png"))
    M = centring(raw, lo, hi)
    cen = cv2.warpAffine(raw, M, (raw.shape[1], raw.shape[0]), borderValue=(128, 128, 128))
    g = cv2.cvtColor(cen, cv2.COLOR_BGR2GRAY).astype(float)
    # crossings of the centreline, measured 0.6 m either side and averaged
    port, stbd = crossings(g, lo, hi, 0.6), crossings(g, lo, hi, -0.6)
    pairs = []
    for x in port:
        near = [s for s in stbd if abs(s - x) < 0.6]
        if near:
            pairs.append((x + near[0]) / 2)
    pairs = sorted(set(round(p, 2) for p in pairs))
    print("centreline crossings x:", pairs)
    circ = [p for p in pairs if 80 < p < 89]
    xc, r_half = (min(circ) + max(circ)) / 2, (max(circ) - min(circ)) / 2
    r = np.hypot(r_half, 0.0)
    pts = {"hd_circle_aft": (min(circ), 0), "hd_circle_fwd": (max(circ), 0), "hd_centre": (xc, 0),
           "hd_circle_port": (xc, r), "hd_circle_stbd": (xc, -r)}
    for i, x in enumerate(p for p in pairs if p < 80 or p > 89):
        pts[f"hd_line{i}"] = (x, 0)
    print("circle centre x %.2f, radius %.2f m" % (xc, r))
    Minv = cv2.invertAffineTransform(M)
    G = dict(l.split(",", 1) for l in (gcp_in / "gcp.csv").read_text(encoding="utf-8").splitlines())
    meas = (gcp_in / "measurements.csv").read_text(encoding="utf-8").splitlines()
    cams = {x.stem: read_cam(x) for x in Path(xmp_dir).glob("pohjantahden_full*.xmp")}
    new_gcp, new_meas = [], []
    for name, (x, y) in pts.items():
        col, row = (x - lo[0]) / PX, (hi[1] - y) / PX
        oc, orow = Minv @ np.array([col, row, 1.0])            # where it is in the raw orthophoto
        P = np.array([[lo[0] + oc * PX, hi[1] - orow * PX, zd]])
        seen = 0
        for st, cam in cams.items():
            u, v, z = project(cam, P, 1280, 720)
            if z[0] > 0 and 5 < u[0] < 1275 and 5 < v[0] < 715:
                new_meas.append((st, name, u[0], v[0]))
                seen += 1
        new_gcp.append((name, x, y, zd))
        print(f"{name}: true ({x:.2f}, {y:.2f}, {zd:.3f}) m, seen in {seen} frames")
    for d, rep in ((out, 1), (out / "pnp", 8)):
        g_lines = [f"{k},{v}" for k, v in G.items()]
        m_lines = list(meas)
        for k in range(rep):
            sfx = "" if rep == 1 else f"_{k}"
            g_lines += [f"{n}{sfx},{x:.4f},{y:.4f},{z:.4f}" for n, x, y, z in new_gcp]
            m_lines += [f"{st}.jpg,{n}{sfx},{u:.2f},{v:.2f}" for st, n, u, v in new_meas]
        (d / "gcp.csv").write_text("\n".join(g_lines) + "\n", encoding="utf-8")
        (d / "measurements.csv").write_text("\n".join(m_lines) + "\n", encoding="utf-8")
    print(f"{len(new_gcp)} helideck points, {len(new_meas)} measurements -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
