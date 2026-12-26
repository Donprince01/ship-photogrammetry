"""RealityScan mesh + texture on top of a COLMAP (ALIKED) alignment.

    python tools_rs_from_colmap.py prepare <dense-work> <rs-dir>
    python tools_rs_from_colmap.py run     <dense-work> <rs-dir>

<dense-work> is a folder made by `step4_hybrid.py prepare` (dense/images = undistorted
images, dense/sparse = PINHOLE text model, fusion-masks = rectified masks,
export/<ship>_report.json = ship frame). Adapted from the Nordic project.

Why: RealityScan's own alignment splits Turva into ~28 components (the helideck
and aerial views end up separate), while COLMAP with ALIKED+LightGlue registers
them in one model. RealityScan keeps the imported COLMAP coordinates, so the
exported OBJ is put in ship metres with the report's transform.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import config
from step4_colmap import transform_obj

RS_EXE = Path(r"C:\Program Files\Epic Games\RealityScan_2.2\RealityScan.exe")


def prepare(dense_work, work):
    dense = dense_work / "dense"
    masks = dense_work / "fusion-masks"
    if work.exists():
        sys.exit(f"{work} exists; delete it to prepare again")
    (work / "images").mkdir(parents=True)
    n = 0
    for src in sorted((dense / "images").rglob("*.jpg")):
        rel = src.relative_to(dense / "images")
        dst = work / "images" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dst)                                   # same volume: no copy
        m = np.asarray(Image.open(masks / rel.parent / f"{rel.name}.png").convert("L")) > 0
        Image.fromarray((m * 255).astype(np.uint8)).save(dst.parent / f"{rel.name}.mask.png")
        n += 1
    # RealityScan resolves image names relative to the folder holding images.txt
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        shutil.copy2(dense / "sparse" / name, work / "images" / name)
    print(f"{n} images + masks in {work}")


def run(dense_work, work):
    out = work / "export"
    out.mkdir(exist_ok=True)
    project = work / f"{config.SHIP_NAME}_colmap.rsproj"
    obj = out / f"{config.SHIP_NAME}_rsc.obj"
    cmd = [str(RS_EXE), "-headless", "-silent", str(work / "crash"), "-stdConsole",
           "-writeProgress", str(work / "progress.txt"), "10", "-set", "appQuitOnError=true",
           "-newScene", "-loadColmap", str(work / "images" / "images.txt"),
           "-selectMaximalComponent", "-save", str(project),
           "-setReconstructionRegionAuto", "-calculateNormalModel",
           "-selectLargeTrianglesRel", "10", "-removeSelectedTriangles", "-cleanModel",
           "-unwrap", "-calculateTexture", "-save", str(project),
           "-exportSelectedModel", str(obj), "-quit"]
    (work / "command.txt").write_text(subprocess.list2cmdline(cmd), encoding="utf-8")
    with open(work / "rs_console.log", "w", encoding="utf-8", errors="replace") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    objs = sorted(out.glob(f"{config.SHIP_NAME}_rsc*.obj"))
    print("RealityScan exit code", r.returncode, "| exported:", [o.name for o in objs])
    if objs:
        report = json.loads((dense_work / "export" / f"{config.SHIP_NAME}_report.json").read_text(encoding="utf-8"))
        final = out / f"{config.SHIP_NAME}_rsc_ship.obj"
        transform_obj(objs[0], final, report)
        print("ship-frame model:", final)
    return r.returncode


if __name__ == "__main__":
    stage, dense_work, work = sys.argv[1], Path(sys.argv[2]).absolute(), Path(sys.argv[3]).absolute()
    if stage == "prepare":
        prepare(dense_work, work)
    elif stage == "run":
        sys.exit(run(dense_work, work))
    else:
        sys.exit(__doc__)
