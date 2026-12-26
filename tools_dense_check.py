"""Measure a COLMAP dense cloud (fused.ply) in ship coordinates.

    python tools_dense_check.py <dense-work>   (e.g. work-dense-full3)

Applies the scale/rotation/translation from <work>/export/<ship>_report.json,
writes <work>/export/dense_views.png (top/side/front density) and prints the
length, the beam per 5 m slice and the overall beam (95th percentile of the
slice widths), so the beam check no longer depends on sparse tie points.
"""
import json
import sys
from pathlib import Path

import numpy as np

import config
from tools_inspect_cloud import view
from PIL import Image, ImageDraw

TYPES = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1", "uint8": "u1",
         "int": "i4", "int32": "i4", "uint": "u4", "short": "i2", "ushort": "u2"}


def export_scaled(work, ply, dest):
    """Write the dense cloud in ship coordinates (metres, X bow-stern, Z up) with colours."""
    work = Path(work).absolute()
    report = json.loads((work / "export" / f"{config.SHIP_NAME}_report.json").read_text(encoding="utf-8"))
    R, t, s = np.asarray(report["rotation"]), np.asarray(report["translation"]), report["scale"]
    with open(ply, "rb") as f:
        fields, n = [], 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                _, kind, name = line.split()
                fields.append((name, "<" + TYPES[kind]))
            elif line == "end_header":
                break
        data = np.fromfile(f, dtype=np.dtype(fields), count=n)
    xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
    p = ((xyz @ R.T) * s + t).astype("<f4")
    out = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                             ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    out["x"], out["y"], out["z"] = p[:, 0], p[:, 1], p[:, 2]
    for c in ("red", "green", "blue"):
        out[c] = data[c] if c in data.dtype.names else 200
    with open(dest, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode("ascii"))
        out.tofile(f)
    print(f"Scaled cloud ({n} points, metres): {dest}")


def read_ply(path):
    with open(path, "rb") as f:
        fields, n = [], 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                _, kind, name = line.split()
                fields.append((name, "<" + TYPES[kind]))
            elif line == "end_header":
                break
        data = np.fromfile(f, dtype=np.dtype(fields), count=n)
    return np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)


def main(work, ply=None):
    work = Path(work).absolute()
    report = json.loads((work / "export" / f"{config.SHIP_NAME}_report.json").read_text(encoding="utf-8"))
    ply = Path(ply) if ply else work / "dense" / "fused.ply"
    pts = read_ply(ply)
    R, t, s = np.asarray(report["rotation"]), np.asarray(report["translation"]), report["scale"]
    p = (pts @ R.T) * s + t
    lo, hi = np.percentile(p, [0.5, 99.5], axis=0)
    print(f"{len(p)} dense points; extent (0.5-99.5%) L {hi[0] - lo[0]:.1f}  B {hi[1] - lo[1]:.1f}  "
          f"H {hi[2] - lo[2]:.1f}  (scale from report {s:.4f})")
    widths = []
    for start in np.arange(lo[0], hi[0], 5.0):
        sel = (p[:, 0] >= start) & (p[:, 0] < start + 5.0)
        if sel.sum() > 500:
            a, b = np.percentile(p[sel, 1], [1, 99])
            widths.append(b - a)
    widths = np.array(widths)
    print("Beam per 5 m slice (1-99%):", " ".join(f"{w:.1f}" for w in widths))
    print(f"Beam: median slice {np.median(widths):.1f}, 95th pct slice {np.percentile(widths, 95):.1f} "
          f"(real {config.SHIP_BEAM_M}); length {hi[0] - lo[0]:.1f} (real {config.SHIP_LENGTH_M})")
    sample = p[np.random.default_rng(0).choice(len(p), min(len(p), 2_000_000), replace=False)]
    views = [view(sample, None, 0, 1)[0], view(sample, None, 0, 2)[0], view(sample, None, 1, 2)[0]]
    out = Image.new("RGB", (900 * 3 + 20, 940))
    d = ImageDraw.Draw(out)
    for i, (im, title) in enumerate(zip(views, ("top: X-Y", "side: X-Z", "front: Y-Z"))):
        out.paste(im, (i * 910, 40))
        d.text((i * 910 + 10, 10), title, fill=(255, 255, 255))
    dest = work / "export" / f"{ply.stem}_views.png"
    out.save(dest)
    print("Views:", dest)


if __name__ == "__main__":
    main(*sys.argv[1:])
