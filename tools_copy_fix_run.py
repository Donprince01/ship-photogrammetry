"""Realign a copy of the user's save with cleaned control points.

    python tools_copy_fix_run.py <from-tag> <new-tag> <cp.csv> [mesh]

Copies gcp_curate3/<from-tag>_copy(.rsproj) to <new-tag>_copy(.rsproj) (the user's files are not
touched), then in RealityScan (headless):
  - switches off the images in <from-tag>_out/duplicates.txt (alignment, meshing, texturing)
  - deletes all control points and imports <cp.csv> (path, point, x, y)
  - aligns again on top of the existing components (with "fresh": deletes them first - that
    blew up on copy3: cameras 1e8 apart), selects the largest component, saves
  - exports control point measurements, the selected component's cameras (XMP, moved out of
    the image folders into <new-tag>_out/cams) and, with "mesh", a normal model + texture.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import tools_save_analyse as T
from step4_realityscan import RS_EXE


def main(src, new, cp_csv, mesh="", fresh="", unlock="", unlock_lens="no"):
    G = T.G.resolve()
    sc, nc, out = G / f"{src}_copy", G / f"{new}_copy", G / f"{new}_out"
    for p in (nc, out):
        shutil.rmtree(p, ignore_errors=True)
    shutil.copytree(sc, nc)
    out.mkdir()
    t = (G / f"{src}_copy.rsproj").read_text(encoding="utf-8").replace(f"{src}_copy\\", f"{new}_copy\\")
    (G / f"{new}_copy.rsproj").write_text(t, encoding="utf-8")
    n_cp = len(set(re.findall(r", (point [^,]+),", (G / f"{src}_out/cp_measurements.csv").read_text(encoding="utf-8"))))
    dups = G / f"{src}_out/duplicates.txt"
    lines = [f'-importImageSelection "{dups}"', "-enableAlignment false", "-enableMeshing false",
             "-enableTexturingAndColoring false", "-deselectAllImages"]
    lines += ["-deleteControlPoint 0"] * n_cp
    lines += [f'-importControlPointsMeasurements "{Path(cp_csv).resolve()}"'] + (["-deleteAllComponents"] if fresh else [])
    # keep only the component the previous run used (aligning a copy with ~69 components crashed RS 2.2)
    comps = re.findall(r'<component name="([^"]*)"', t)
    keep_file = G / f"{src}_out/component.txt"
    if not fresh and keep_file.exists():
        keep = keep_file.read_text(encoding="utf-8").strip()
        if keep in comps:
            lines += [f"-deleteComponent {i}" for i in reversed(range(len(comps))) if comps[i] != keep]
    proj = G / f"{new}_copy.rsproj"
    if unlock:      # file of image stems: pose prior "pose" (2, can move); lens stays fixed unless unlock_lens (per-image lens solve blew up: k2=-297)
        stems = Path(unlock).read_text(encoding="utf-8").split()
        lines += [f"-selectImage g/{st}/ union" for st in stems]
        lines += ["-editInputSelection inpPose=2"] + ([] if unlock_lens == "no" else [
                  "-editInputSelection inpCalibration=0", "-editInputSelection inpDistortion=0"]) + ["-deselectAllImages"]
    lines += ["-align", f'-save "{proj}"']
    for d in T.IMG_DIRS:
        assert not any(d.rglob("*.xmp")), f"xmp files already in {d}"
    rs(out, proj, lines, "align")
    # every align makes new components; "Component 0 (n)" of the newest batch is its largest.
    # (selectMaximalComponent kept picking an older, larger component: cameras did not change)
    comps = re.findall(r'<component name="([^"]*)"[^>]*fileName="[^"]*sfm(\d+)\.dat"', proj.read_text(encoding="utf-8"))
    newest = max((c for c in comps if c[0].startswith("Component 0")), key=lambda c: int(c[1]))[0]
    print("selected newest component:", newest, flush=True)
    (out / "component.txt").write_text(newest + "\n", encoding="utf-8")
    lines = [f'-selectComponent "{newest}"', f'-exportControlPointsMeasurements "{out / "cp_measurements.csv"}"',
             "-exportXMPForSelectedComponent"]
    if mesh:
        lines += ["-setReconstructionRegionAuto", "-calculateNormalModel", "-selectLargestModelComponent",
                  "-invertTrianglesSelection", "-removeSelectedTriangles",
                  "-unwrap", "-calculateTexture", f'-save "{proj}"',
                  f'-exportSelectedModel "{out / "model.obj"}" "{T.ROOT.resolve() / "rs_export_absolute.xml"}"']
    rs(out, proj, lines, "export")
    cams, n = out / "cams", 0
    for d in T.IMG_DIRS:
        for x in d.rglob("*.xmp"):
            dst = cams / x.parent.relative_to(T.W)
            dst.mkdir(parents=True, exist_ok=True)
            x.replace(dst / x.name)
            n += 1
    print(n, "camera files moved to", cams, flush=True)


def rs(out, proj, lines, name):
    rscmd = out / f"{name}.rscmd"
    rscmd.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cmd = [str(RS_EXE), "-headless", "-silent", str(out / "crash"), "-stdConsole", "-set", "appQuitOnError=true",
           "-load", str(proj), "-execRSCMD", str(rscmd), "-quit"]
    with open(out / f"rs_log_{name}.txt", "w", encoding="utf-8", errors="replace") as f:
        print(f"RS {name} exit", subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
