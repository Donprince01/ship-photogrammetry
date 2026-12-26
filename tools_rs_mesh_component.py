"""Mesh + texture single RealityScan components and export each as its own OBJ.

    python tools_rs_mesh_component.py <project.rsproj> <out-dir> "<component name>" ["<component name>" ...]

Loads the project headless, selects the component, sets the reconstruction region
automatically, builds a normal-detail mesh, removes oversized triangles, cleans,
unwraps, textures and exports <out-dir>/<safe name>/piece.obj. The source project is
never saved (each component is worked on in memory only), so the original stays as is.
"""
import re
import subprocess
import sys
import time
from pathlib import Path

RS_EXE = Path(r"C:\Program Files\Epic Games\RealityScan_2.2\RealityScan.exe")


def mesh_component(project, out_dir, name):
    safe = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    d = (Path(out_dir) / safe).absolute()
    d.mkdir(parents=True, exist_ok=True)
    obj = d / "piece.obj"
    cmd = [str(RS_EXE), "-headless", "-silent", str(d / "crash"), "-stdConsole",
           "-writeProgress", str(d / "progress.txt"), "10", "-set", "appQuitOnError=true",
           "-load", str(Path(project).absolute()), "-selectComponent", name,
           "-setReconstructionRegionAuto", "-calculateNormalModel",
           "-selectLargeTrianglesRel", "10", "-removeSelectedTriangles", "-cleanModel",
           "-unwrap", "-calculateTexture", "-exportSelectedModel", str(obj), "-quit"]
    t = time.time()
    with open(d / "rs_console.log", "w", encoding="utf-8", errors="replace") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    objs = sorted(d.glob("piece*.obj"))
    print(f"{name}: exit {r.returncode}, {time.time() - t:.0f} s, exported {[o.name for o in objs]}", flush=True)
    return objs


if __name__ == "__main__":
    for n in sys.argv[3:]:
        mesh_component(sys.argv[1], sys.argv[2], n)
