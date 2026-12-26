"""Load the user's model export (usermodel_mm.obj, one group per Rhino object) -> V (mm), F, group id per face, group names."""
import numpy as np
from pathlib import Path

def load(path="work-rs-data2/usermodel/usermodel_mm.obj"):
    cache = Path(path).with_suffix(".npz")
    if cache.exists() and cache.stat().st_mtime > Path(path).stat().st_mtime:
        z = np.load(cache, allow_pickle=True)
        return z["V"], z["F"], z["G"], list(z["names"])
    names, vs, fs, gs = [], [], [], []
    cur_v, cur_f = [], []
    def flush():
        if cur_f:
            fs.append(np.array(" ".join(cur_f).split(), np.int64).reshape(-1, 3) - 1)
            gs.append(np.full(len(fs[-1]), len(names) - 1, np.int32))
    with open(path) as f:
        for line in f:
            c = line[0]
            if c == "v":
                cur_v.append(line[2:])
            elif c == "f":
                cur_f.append(line[2:])
            elif c == "g":
                flush(); cur_f = []
                names.append(line[2:].strip())
    flush()
    V = np.array(" ".join(cur_v).split(), np.float64).reshape(-1, 3)
    F = np.vstack(fs); G = np.concatenate(gs)
    np.savez(cache, V=V, F=F, G=G, names=np.array(names, object))
    return V, F, G, names
