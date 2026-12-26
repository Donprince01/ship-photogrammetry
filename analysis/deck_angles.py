import collections, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"C:\Projects\Turva-Photogrammetry")
import tools_cp_crossref as X_, tools_save_analyse as T
from tools_gcp_from_hull import read_cam

G = T.G.resolve(); out = G / "t6_out"
cams = {}
for x in (out / "cams").rglob("*.xmp"):
    c = read_cam(x)
    if c: cams[x.stem.lower()] = c
X = {2: [0.04, -31.89, 11.16], 23: [-0.09, -38.99, 10.93], 44: [-4.34, -25.93, 11.33], 45: [-0.25, -26.05, 11.28], 46: [3.6, -26.16, 11.35]}
P = np.array(list(X.values())); c0 = P.mean(0)
n = np.linalg.svd(P - c0)[2][2]
print("normal", n.round(3))
clicked = set()
for l in open(G / "p05/cp_merged.csv", encoding="utf-8"):
    q = [s.strip() for s in l.split(",")]
    if q[1] == "point 23": clicked.add(Path(q[0]).stem.lower())
A = collections.defaultdict(list)
for k, c in cams.items():
    d = (c["C"] - c0) / np.linalg.norm(c["C"] - c0)
    a = np.degrees(np.arccos(abs(d @ n)))
    A["clicked" if k in clicked else "other"].append((round(a), k))
for g, v in A.items():
    v.sort()
    print(g, len(v), "angles min/median:", v[0][0], v[len(v) // 2][0], "| lowest:", v[:8])
