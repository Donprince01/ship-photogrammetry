"""Level, align and scale an OBJ whose Z is already roughly up (e.g. a RealityScan export).

  python tools_scale_obj.py <in.obj> <out.obj> [--length 66.3] [--bow +x|-x]

1. yaw: rotate about Z so the hull is narrowest in Y (length along X);
2. length = 0.3..99.7 percentile X extent of the bulk (outlier vertices ignored);
3. scale to --length (default config.SHIP_LENGTH_M), midship X = 0, centreline Y = 0,
   waterline Z = 0 (0.5 percentile of Z);
4. bow towards +X (use --bow -x if the input had it the other way round).
Prints measured beam and height after scaling, for comparison with the GA.
"""
import argparse
from pathlib import Path

import numpy as np

import config


def rot_z(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--length", type=float, default=config.SHIP_LENGTH_M)
    ap.add_argument("--bow", choices=("+x", "-x"), default="+x")
    o = ap.parse_args()

    lines = o.src.read_text(encoding="utf-8").splitlines(keepends=True)
    used = {int(t.split("/")[0]) - 1 for l in lines if l.startswith("f ") for t in l.split()[1:]}
    V = np.array([l.split()[1:4] for l in lines if l.startswith("v ")], dtype=float)
    P = V[sorted(used)]
    med = np.median(P, axis=0)
    mad = np.median(np.abs(P - med), axis=0) * 1.4826 + 1e-9
    P = P[np.all(np.abs(P - med) < 5 * mad, axis=1)]

    widths = [(np.subtract(*np.percentile((P @ rot_z(d).T)[:, 1], [99, 1])), d) for d in np.arange(-90, 90, 0.25)]
    yaw = min(widths)[1]
    R = rot_z(yaw)
    if o.bow == "-x":
        R = rot_z(180) @ R
    Q = P @ R.T
    lo, hi = np.percentile(Q, [0.3, 99.7], axis=0)
    k = o.length / (hi[0] - lo[0])
    c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, np.percentile(Q[:, 2], 0.5)])

    out = []
    for l in lines:
        f = l.split()
        if f and f[0] in ("v", "vn"):
            v = R @ np.asarray(f[1:4], dtype=float)
            if f[0] == "v":
                v = (v - c) * k
            l = " ".join([f[0], *(f"{x:.5f}" for x in v), *f[4:]]) + "\n"
        out.append(l)
    o.dst.write_text("".join(out), encoding="utf-8")
    print(f"yaw {yaw:+.2f} deg, scale x{k:.4f}")
    print(f"length {o.length:.1f} m, beam (1-99 pct) {np.subtract(*np.percentile(Q[:, 1], [99, 1])) * k:.1f} m, "
          f"height {(np.percentile(Q[:, 2], 99.7) - c[2]) * k:.1f} m (GA beam {config.SHIP_BEAM_M})")
    print(f"Wrote {o.dst}")


if __name__ == "__main__":
    main()
