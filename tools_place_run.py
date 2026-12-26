"""RealityScan run export (metres) -> <name>_mm.obj with its own texture name, then into Rhino.

    python tools_place_run.py <run-dir> <name> <layer title>
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent


def main(run_dir, name, layer):
    ex = Path(run_dir) / "export"
    out = Path(run_dir) / name
    out.mkdir(exist_ok=True)
    shutil.copy(next(ex.glob("*_diffuse.png")), out / f"{name}_diffuse.png")
    (out / f"{name}.mtl").write_text(f"newmtl m\nKd 1 1 1\nmap_Kd {name}_diffuse.png\n")
    vs, nf = [], 0
    with open(next(ex.glob("piece*.obj"))) as f, open(out / f"{name}_mm.obj", "w") as g:
        g.write(f"mtllib {name}.mtl\n")
        for line in f:
            if line.startswith("v "):
                p = [float(q) for q in line.split()[1:4]]
                vs.append(p)
                g.write("v %.2f %.2f %.2f\n" % tuple(q * 1000 for q in p))
            elif line.startswith("mtllib"):
                continue
            elif line.startswith("usemtl"):
                g.write("usemtl m\n")
            else:
                nf += line.startswith("f ")
                g.write(line)
    V = np.array(vs)
    print(f"{nf} faces, box {V.min(0).round(1)} .. {V.max(0).round(1)} m, median {np.median(V, 0).round(1)}", flush=True)
    subprocess.run([sys.executable, "-u", str(ROOT / "tools_rhino_pieces.py"), "place", str(out / f"{name}_mm.obj"), layer],
                   cwd=ROOT)


if __name__ == "__main__":
    main(*sys.argv[1:])
