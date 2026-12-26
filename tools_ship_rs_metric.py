"""Camera files (XMP, locked, absolute) for RealityScan, so that its camera set counts as metric (25 Dec 2026).

RealityScan refuses depth pictures in meshing while a camera set is "non-metric", and a set loaded from COLMAP files always is. With the same
cameras written next to the photos as locked, absolute positions, its own alignment makes a metric set out of them without moving them.

  python tools_ship_rs_metric.py make --out m1 [--input rs1] [--box x0 x1 y0 y1 z0 z1 --share .4 --cm 3]     -> ship-rs/<out>/input (hard links + .xmp), masks.rscmd, images.imagelist
  python tools_ship_rs_metric.py compare --out m1 --csv <exported cameras>                                   -> how far the aligned cameras are from ours
Scene axes as the COLMAP import gives them: (x, z, -y) of the ship."""
import argparse, json, os
from pathlib import Path

import numpy as np

import tools_ship_points as SP

OUT = Path("work-rs-data2/ship-rs"); Q = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)                       # ship -> RealityScan's scene
XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description xcr:Version="3" xcr:PosePrior="locked" xcr:Coordinates="absolute"
       xcr:DistortionModel="brown3" xcr:FocalLength35mm="{f35:.9f}" xcr:Skew="0" xcr:AspectRatio="{asp:.9f}"
       xcr:PrincipalPointU="{ppu:.9f}" xcr:PrincipalPointV="{ppv:.9f}" xcr:CalibrationPrior="exact"
       xcr:CalibrationGroup="-1" xcr:DistortionGroup="-1" xcr:InTexturing="1" xcr:InMeshing="1"
       xmlns:xcr="http://www.capturingreality.com/ns/xcr/1.1#">
      <xcr:Rotation>{R}</xcr:Rotation>
      <xcr:Position>{C}</xcr:Position>
      <xcr:DistortionCoeficients>0 0 0 0 0 0</xcr:DistortionCoeficients>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
"""


def sees(cams, box, n=8):
    """share of the box's points inside each photo, and the size of one pixel there (cm)"""
    b = np.array(box, float).reshape(3, 2); P = np.stack(np.meshgrid(*[np.linspace(a, c, n) for a, c in b], indexing="ij"), -1).reshape(-1, 3); s, r = [], []
    for c in cams:
        q = P @ np.asarray(c["R"]).T + np.asarray(c["t"]); z = q[:, 2]; u, v = c["fx"] * q[:, 0] / z + c["cx"], c["fy"] * q[:, 1] / z + c["cy"]; k = (z > .5) & (u > 0) & (v > 0) & (u < c["w"]) & (v < c["h"]); s.append(k.mean()); r.append(100 * np.median(z[k]) / c["fx"] if k.any() else 1e9)
    return np.array(s), np.array(r)


def make(o):
    src, out = OUT / o.input / "input", OUT / o.out; (out / "input").mkdir(parents=True, exist_ok=True); cams = SP.cameras(); have = {p.name for p in src.iterdir()}; cams = [c for c in cams if c["name"] in have]
    if o.box:
        s, r = sees(cams, o.box); C = np.array([-np.asarray(c["R"]).T @ np.asarray(c["t"]) for c in cams]); b = np.array(o.box, float).reshape(3, 2); side = np.sign(b[1].mean()) if b[1, 0] * b[1, 1] > 0 else 0
        k = (s >= o.share) & (r <= o.cm) & ((C[:, 1] * side > min(abs(b[1]))) if side else True); cams = [c for c, a in zip(cams, k) if a]; print(f"{len(cams)} photos show at least {100 * o.share:.0f}% of the box at {o.cm} cm a pixel or finer" + (", from its own side" if side else ""))
    names, masks = [], []
    for c in cams:
        n = c["name"]; p = out / "input" / n; m = n + ".mask.png"
        for f in (n, m):
            if (src / f).is_file() and not (out / "input" / f).exists(): os.link(src / f, out / "input" / f)
        R = np.asarray(c["R"], float) @ Q.T; C = Q @ (-np.asarray(c["R"], float).T @ np.asarray(c["t"], float)); big = max(c["w"], c["h"])
        p.with_suffix(".xmp").write_text(XMP.format(f35=c["fx"] * 36 / big, asp=c["fx"] / c["fy"], ppu=(c["cx"] - c["w"] / 2) / big, ppv=(c["cy"] - c["h"] / 2) / big, R=" ".join(f"{v:.12f}" for v in R.ravel()), C=" ".join(f"{v:.9f}" for v in C)), encoding="utf-8")
        names.append(str(p.resolve())); masks.append(str((out / "input" / m).resolve()) if (out / "input" / m).exists() else "")
    (out / "images.imagelist").write_text("\n".join(names) + "\n", encoding="utf-8")
    (out / "masks.rscmd").write_text("".join(f'-setImageLayer {i} "{m}" mask\n' for i, m in enumerate(masks) if m), encoding="utf-8"); (out / "photos.json").write_text(json.dumps([Path(n).name for n in names]), encoding="utf-8"); print(len(names), "photos with camera files in", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("step", choices=("make",)); p.add_argument("--out", required=True); p.add_argument("--input", default="rs1"); p.add_argument("--box", type=float, nargs=6); p.add_argument("--share", type=float, default=.4); p.add_argument("--cm", type=float, default=3); o = p.parse_args(); make(o)
