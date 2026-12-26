"""Mesh + texture a copy of an aligned save, leaving out pictures whose cameras disagree with the clicks.

    python tools_mesh_run.py <src-tag> <new-tag> [max_img_err_px=8] [component name | max] [all|locked|good]

<src-tag>_copy is copied to <new-tag>_copy. Pictures switched off for meshing and texturing:
  - the duplicates in <src-tag>_out/duplicates.txt (or copy3_out/duplicates.txt)
  - pictures whose control point clicks are, by median, more than max_img_err_px from where the other
    pictures put those points (<src-tag>_out/cp_report.csv): their camera is off and would smear
    ghost surfaces into the mesh.
Then: select the component (component.txt of the source run, or the largest), normal-detail model,
largest model part only, unwrap, texture, export to <new-tag>_out/model.obj (absolute coordinates).
"""
import collections
import csv
import re
import shutil
import sys

import numpy as np

import tools_save_analyse as T
from tools_copy_fix_run import rs


def main(src, new, max_err=8.0, comp="", mode="all", detail="normal"):
    max_err = float(max_err)
    G = T.G.resolve()
    sc, nc, out = G / f"{src}_copy", G / f"{new}_copy", G / f"{new}_out"
    for p in (nc, out):
        shutil.rmtree(p, ignore_errors=True)
    shutil.copytree(sc, nc)
    out.mkdir()
    t = (G / f"{src}_copy.rsproj").read_text(encoding="utf-8").replace(f"{src}_copy\\", f"{new}_copy\\")
    proj = G / f"{new}_copy.rsproj"
    proj.write_text(t, encoding="utf-8")
    files = [(G / f.replace("\\", "/")).resolve() for f in re.findall(r'<input [^>]*?fileName="([^"]*)"', t)]
    by_stem = collections.defaultdict(list)
    for f in files:
        by_stem[f.stem].append(f)
    img = collections.defaultdict(list)
    for r in csv.DictReader(open(G / f"{src}_out/cp_report.csv", encoding="utf-8")):
        if r["err_px"]:
            img[r["image"].split(":")[-1]].append(min(float(r["err_px"]), 1e4))
    bad = sorted(s for s, v in img.items() if np.median(v) > max_err)
    bad_paths = [f for s in bad for f in by_stem.get(s, [])]
    if mode in ("locked", "good"):
        # mesh only with well pinned-down cameras: locked ones (absPrior="fixed") and, for "good", free
        # ones with >= 3 clicks within 3 px (free cameras seen from one side drift in depth / zoom)
        locked = {(G / f.replace("\\", "/")).resolve() for f in re.findall(r'<input fileName="([^"]*)"[^>]*absPrior="fixed"', t)}
        good = {s for s, v in img.items() if sum(e < 3 for e in v) >= 3 and np.median(v) <= 3} if mode == "good" else set()
        bad_paths = sorted({f for f in files if f not in locked and f.stem not in good} | set(bad_paths))
        print(f"mode {mode}: {len(locked)} locked, {len(good)} good free cameras kept for meshing", flush=True)
    (out / "excluded_from_mesh.txt").write_text("\n".join(str(f).replace("/", "\\") for f in bad_paths) + "\n", encoding="utf-8")
    dups = G / f"{src}_out/duplicates.txt"
    if not dups.exists():
        dups = G / "copy3_out/duplicates.txt"
    keep = (G / f"{src}_out/component.txt").read_text(encoding="utf-8").strip() if (G / f"{src}_out/component.txt").exists() else ""
    comp = comp or keep or "max"
    lines = [f'-importImageSelection "{dups}"', "-enableAlignment false", "-enableMeshing false",
             "-enableTexturingAndColoring false", "-deselectAllImages",
             f'-importImageSelection "{out / "excluded_from_mesh.txt"}"', "-enableMeshing false",
             "-enableTexturingAndColoring false", "-deselectAllImages",
             "-selectMaximalComponent" if comp == "max" else f'-selectComponent "{comp}"',
             "-setReconstructionRegionAuto", "-calculateHighModel" if detail == "high" else "-calculateNormalModel", "-selectLargestModelComponent",
             "-invertTrianglesSelection", "-removeSelectedTriangles", "-unwrap", "-calculateTexture",
             f'-save "{proj}"',
             f'-exportSelectedModel "{out / "model.obj"}" "{T.ROOT.resolve() / "rs_export_absolute.xml"}"']
    print(f"{len(bad)} pictures left out of the mesh (median click error > {max_err} px):", ", ".join(bad), flush=True)
    rs(out, proj, lines, "mesh")


if __name__ == "__main__":
    main(*sys.argv[1:])
