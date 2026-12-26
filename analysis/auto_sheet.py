"""Check sheet from an automatic point CSV. usage: auto_sheet.py in.csv out.jpg [n] [seed]"""
import sys, csv, numpy as np
import tools_auto_points as A
from tools_sil_eval import read_cameras
f, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 20; sd = int(sys.argv[4]) if len(sys.argv) > 4 else 0
rows = list(csv.DictReader(open(f, encoding="utf-8")))
rng = np.random.default_rng(sd); pick = sorted(rng.choice(len(rows), min(n, len(rows)), replace=False))
cams = A.Cams(read_cameras(A.BA))
keep = []
for k in pick:
    r = rows[k]
    obs = [(o.split("@")[0], np.array(list(map(float, o.split("@")[1].split(","))))) for o in r["obs"].split(";")]
    keep.append(dict(X=np.array([float(r[c]) for c in "xyz"]), views=int(r["views"]), scenes=int(r["scenes"]), angle=float(r["angle_deg"]),
                     rms=float(r["rms_px"]), sigma=float(r["sigma_cm"]) / 100, loso=float(r["loso_cm"]) / 100, dist=float(r["dist_cm"]) / 100,
                     region=r["region"] + " #" + r["point"].split()[-1], obs=obs))
A.sheet(cams, keep, out)
