"""Realign a copy of a t9-style project with the Rhino control point positions as ground control.

    python tools_gcp_rhino_run.py <from-tag> <new-tag> <cp.csv> <gcp.csv> [fresh]

gcp.csv: point,x,y,z,accuracy (metres, Rhino frame: X = bow, Z up). Same as tools_copy_fix_run.py
(copy, duplicates off, clicks re-imported, align, export XMP cameras + click measurements), plus:
the project and output coordinate systems are set to Local:1 (Euclidean) and every point in
gcp.csv becomes a ground control point (type 1) with its accuracy, and components georeferenced
by control points are merged. The user's files are not touched.
"""
import re
import shutil
import sys
from pathlib import Path

import tools_save_analyse as T
from tools_copy_fix_run import rs


def main(src, new, cp_csv, gcp_csv, fresh=""):
    G = T.G.resolve()
    sc, nc, out = G / f"{src}_copy", G / f"{new}_copy", G / f"{new}_out"
    for p in (nc, out):
        shutil.rmtree(p, ignore_errors=True)
    shutil.copytree(sc, nc)
    out.mkdir()
    t = (G / f"{src}_copy.rsproj").read_text(encoding="utf-8").replace(f"{src}_copy\\", f"{new}_copy\\")
    proj = G / f"{new}_copy.rsproj"
    proj.write_text(t, encoding="utf-8")
    n_cp = len(set(re.findall(r", (point [^,]+),", (G / f"{src}_out/cp_measurements.csv").read_text(encoding="utf-8"))))
    lines = ["-setProjectCoordinateSystem Local:1", "-setOutputCoordinateSystem Local:1",
             "-set sfmMergeGeoreferencedComponents=true"]
    dups = G / f"{src}_out/duplicates.txt"
    extra = G / f"{new}_exclude.txt"          # optional: more images to leave out (set-aside photos)
    if extra.exists():
        old = dups.read_text(encoding="utf-8") if dups.exists() else ""
        dups = out / "duplicates.txt"
        dups.write_text(old + extra.read_text(encoding="utf-8"), encoding="utf-8")
    if dups.exists():
        lines += [f'-importImageSelection "{dups}"', "-enableAlignment false", "-enableMeshing false",
                  "-enableTexturingAndColoring false", "-deselectAllImages"]
    lines += ["-deleteControlPoint 0"] * n_cp
    lines += [f'-importControlPointsMeasurements "{Path(cp_csv).resolve()}"']
    for line in Path(gcp_csv).read_text(encoding="utf-8").splitlines():
        q = [v.strip() for v in line.split(",")]
        name, x, y, z = q[:4]
        ax, ay, az = q[4:7] if len(q) >= 7 else [q[4]] * 3          # per-axis accuracy allowed
        lines.append(f'-selectControlPoint "{name}"')
        for kv in ("gpType=1", f"gpP1={x}", f"gpP2={y}", f"gpP3={z}", f"gpuP1={ax}", f"gpuP2={ay}", f"gpuP3={az}"):
            lines.append(f'-editControlPointSelection "{kv}"')
    comps = re.findall(r'<component name="([^"]*)"', t)
    if fresh:
        lines.append("-deleteAllComponents")
    else:
        keep_file = G / f"{src}_out/component.txt"
        if keep_file.exists() and keep_file.read_text(encoding="utf-8").strip() in comps:
            keep = keep_file.read_text(encoding="utf-8").strip()
            lines += [f"-deleteComponent {i}" for i in reversed(range(len(comps))) if comps[i] != keep]
    lines += ["-align", f'-save "{proj}"']
    for d in T.IMG_DIRS:
        assert not any(d.rglob("*.xmp")), f"xmp files already in {d}"
    rs(out, proj, lines, "align")
    comps = re.findall(r'<component name="([^"]*)"[^>]*fileName="[^"]*sfm(\d+)\.dat"', proj.read_text(encoding="utf-8"))
    newest = max((c for c in comps if c[0].startswith("Component 0")), key=lambda c: int(c[1]))[0]
    print("selected newest component:", newest, flush=True)
    (out / "component.txt").write_text(newest + "\n", encoding="utf-8")
    rs(out, proj, [f'-selectComponent "{newest}"', f'-exportControlPointsMeasurements "{out / "cp_measurements.csv"}"',
                   "-exportXMPForSelectedComponent"], "export")
    cams, n = out / "cams", 0
    for d in T.IMG_DIRS:
        for x in d.rglob("*.xmp"):
            dst = cams / x.parent.relative_to(T.W)
            dst.mkdir(parents=True, exist_ok=True)
            x.replace(dst / x.name)
            n += 1
    print(n, "camera files moved to", cams, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
