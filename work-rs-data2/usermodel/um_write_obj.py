"""Write the user's model as OBJ meshes in metres for tools_shipsdf_sections.py: full model and hull-only (no pods / propeller)."""
import sys, json, numpy as np
sys.path.insert(0, "work-rs-data2/usermodel")
from um_load import load
V, F, G, names = load()
app = [i for i, n in enumerate(names) if n.split("|")[1].startswith(("block:", "Solid"))]
def write(path, Fs):
    used = np.unique(Fs); remap = np.full(len(V), -1, np.int64); remap[used] = np.arange(len(used))
    with open(path, "w") as f:
        np.savetxt(f, V[used] / 1000.0, fmt="v %.5f %.5f %.5f")
        np.savetxt(f, remap[Fs] + 1, fmt="f %d %d %d")
    print("wrote", path, len(used), "vertices", len(Fs), "faces")
write("work-rs-data2/usermodel/usermodel_m.obj", F)
write("work-rs-data2/usermodel/usermodel_hull_m.obj", F[~np.isin(G, app)])
json.dump({"s": 1.0, "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0], "note": "user's model is already in the Rhino frame (written in metres)"},
          open("work-rs-data2/usermodel/identity.json", "w"))
