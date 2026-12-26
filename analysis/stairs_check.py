import csv, ntpath, numpy as np
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
def proj(key, X):
    R, t, (f, cx, cy, kk) = seed[key]; q = R @ X + t; a, b = q[0] / q[2], q[1] / q[2]; d = 1 + kk * (a * a + b * b)
    return np.array([f * a * d + cx, f * b * d + cy])
P = {x["point"]: np.array([float(x[c]) for c in "xyz"]) for x in csv.DictReader(open(f"{S}/tri_878889_check.csv", encoding="utf-8"))}
rows = list(csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")))
for lab, other in (("point 88", "point 89"), ("point 89", "point 88")):
    for r in rows:
        if len(r) < 4 or r[1].strip() != lab: continue
        key = ntpath.basename(r[0]).casefold()
        if key not in seed: continue
        uv = np.array([float(r[2]), float(r[3])])
        e_own, e_oth = np.linalg.norm(proj(key, P[lab]) - uv), np.linalg.norm(proj(key, P[other]) - uv)
        if e_own > 15:
            print(f"{lab} {ntpath.basename(r[0]):45s} err own {e_own:6.1f} px, to {other[6:]} {e_oth:6.1f} px")
