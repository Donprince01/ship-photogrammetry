"""Texture a mesh (metres, Rhino frame) with an aligned RealityScan project's cameras.

    python tools_rs_retexture.py <project.rsproj> <mesh_m.obj> <out-dir> <name>

RealityScan imports a model in its internal frame, which is shifted from the
absolute (control point) frame. The shift is measured once per project by importing
the mesh and exporting it with rs_export_absolute.xml (out-dir/internal_offset.txt);
the mesh is then imported shifted by minus that offset, unwrapped and textured, and
exported in the absolute frame. Finally writes out-dir/<name>_mm.obj (mm, Rhino
frame) with its own <name>.mtl / <name>_diffuse.png, so Rhino never mixes up
textures that share RealityScan's default file name.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from step4_realityscan import RS_EXE
from tools_icp import read_obj

PARAMS = str(Path(__file__).parent.absolute() / "rs_export_absolute.xml")


def rs(project, out, *cmds):
    cmd = [str(RS_EXE), "-headless", "-silent", str(out / "crash"), "-stdConsole", "-set", "appQuitOnError=true",
           "-load", str(project), *cmds, "-quit"]
    with open(out / "rs_log.txt", "a", encoding="utf-8", errors="replace") as log:
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode


def shifted(src, dst, o):
    with open(src) as f, open(dst, "w") as g:
        for line in f:
            if line.startswith("v "):
                p = np.array(list(map(float, line.split()[1:4]))) - o
                g.write("v %.5f %.5f %.5f\n" % tuple(p))
            else:
                g.write(line)


def main(project, mesh, out_dir, name, save_as=None):
    """save_as: also save the project with the textured model in it (for checking in the GUI)."""
    project, mesh, out = Path(project).absolute(), Path(mesh).absolute(), Path(out_dir).absolute()
    out.mkdir(parents=True, exist_ok=True)
    off_file = out / "internal_offset.txt"
    if not off_file.exists():
        probe = out / "probe"
        probe.mkdir(exist_ok=True)
        # unwrap first: exporting an imported model without texture coordinates crashes RS 2.2
        rs(project, out, "-importModel", str(mesh), "-unwrap", "-exportSelectedModel", str(probe / "probe.obj"), PARAMS)
        A, _ = read_obj(mesh)
        B, _ = read_obj(next(probe.glob("probe*.obj")))
        o = (B - A).mean(0)
        print("internal offset", o.round(5), "spread", (B - A).std(0).max())
        np.savetxt(off_file, o)
    o = np.loadtxt(off_file)
    inner = out / f"{name}_internal.obj"
    shifted(mesh, inner, o)
    rs(project, out, "-importModel", str(inner), "-unwrap", "-calculateTexture",
       "-exportSelectedModel", str(out / f"{name}_rs.obj"), PARAMS,
       *(["-save", str(Path(save_as).absolute())] if save_as else []))
    obj = next(out.glob(f"{name}_rs*.obj"))
    A, _ = read_obj(mesh)
    B, _ = read_obj(obj)
    print(f"exported {len(B)} vertices, max offset from input {np.abs(B - A).max():.5f} m")
    png = next(out.glob(f"{name}_rs*_diffuse.png"))
    shutil.copy(png, out / f"{name}_diffuse.png")
    (out / f"{name}.mtl").write_text(f"newmtl m\nKd 1 1 1\nmap_Kd {name}_diffuse.png\n", encoding="utf-8")
    with open(obj) as f, open(out / f"{name}_mm.obj", "w") as g:
        g.write(f"mtllib {name}.mtl\n")
        for line in f:
            if line.startswith("v "):
                p = line.split()
                g.write("v %.2f %.2f %.2f\n" % (float(p[1]) * 1000, float(p[2]) * 1000, float(p[3]) * 1000))
            elif line.startswith("mtllib"):
                continue
            elif line.startswith("usemtl"):
                g.write("usemtl m\n")
            else:
                g.write(line)
    print("->", out / f"{name}_mm.obj")


if __name__ == "__main__":
    main(*sys.argv[1:])
