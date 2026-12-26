"""v14: the full geometry build from all locked cameras (gcp_curate3/mesh1) -> mm OBJ with
its own texture name, and renders of v7 vs v14 from six sides (gcp_curate3/cmp_v7_v14.png)."""
import shutil
from pathlib import Path

import cv2
import numpy as np

from tools_deck_check import read_textured
from tools_render_match import render
from tools_sil_shot import look_at

W = Path(__file__).parent / "work-rs-data2"
import sys
run, ver = (sys.argv[1:3] if len(sys.argv) > 2 else ("mesh1", "v14"))
ex, out, name = W / f"gcp_curate3/{run}/export", W / f"gcp_curate3/{run}/{ver}", f"turva_curate3_{ver}"
out.mkdir(exist_ok=True)
shutil.copy(ex / "piece_u1_v1_diffuse.png", out / f"{name}_diffuse.png")
(out / f"{name}.mtl").write_text(f"newmtl m\nKd 1 1 1\nmap_Kd {name}_diffuse.png\n")
with open(ex / "piece_0000000.obj") as f, open(out / f"{name}_mm.obj", "w") as g:
    g.write(f"mtllib {name}.mtl\n")
    for line in f:
        if line.startswith("v "):
            g.write("v %.2f %.2f %.2f\n" % tuple(float(q) * 1000 for q in line.split()[1:4]))
        elif line.startswith("mtllib"):
            continue
        elif line.startswith("usemtl"):
            g.write("usemtl m\n")
        else:
            g.write(line)
print("->", out / f"{name}_mm.obj", flush=True)
meshes = {"v7": W / "gcp_deckcam/run1/retex/turva_deckcam_v7_mm.obj", "v14": W / "gcp_curate3/mesh1/v14/turva_curate3_v14_mm.obj"}
if ver != "v14":
    meshes[ver] = out / f"{name}_mm.obj"
views = {"port": (50, 160, 25), "stbd": (50, -160, 25), "bow": (190, -40, 35), "stern": (-90, 30, 30),
         "stern_high": (-60, -20, 70), "stern_high_port": (-60, 30, 60)}
w, h = 900, 500
L, rows = {}, []
for n, o in meshes.items():
    V, T, F = read_textured(str(o))
    L[n] = (V / 1000, T, F, cv2.imread(str(o).replace("_mm.obj", "_diffuse.png")))
    print(n, len(F), "faces", (V / 1000).min(0).round(1), (V / 1000).max(0).round(1), flush=True)
for vn, c in views.items():
    row = []
    for n, (V, T, F, tex) in L.items():
        C = np.array(c, float)
        img, ids = render(V, T, F, tex, look_at(C, np.array([50.0, 0, 8])), C, 50 / 36 * w, w, h)
        img[ids < 0] = 255
        cv2.putText(img, f"{n} {vn}", (10, 30), 0, 0.8, (0, 0, 255), 2)
        row.append(img)
    rows.append(np.hstack(row))
    print("view", vn, flush=True)
cv2.imwrite(str(W / f"gcp_curate3/cmp_v7_v14_{ver}.png" if ver != "v14" else W / "gcp_curate3/cmp_v7_v14.png"), np.vstack(rows))
print("done", flush=True)
