import csv, ntpath, sys, collections, numpy as np
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry/scratch")
from ba12h import seed, src, P, proj
for p in ("point 7", "point 8", "point 24", "point 69"): print(p, np.round(P[p], 2))
rows = list(csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")))
per = collections.defaultdict(list)
for r in rows:
    if len(r) < 4 or r[1].strip() not in ("point 7", "point 8", "point 24"): continue
    key = ntpath.basename(r[0]).casefold()
    if key not in seed: continue
    e = proj(key, P[r[1].strip()]) - np.array([float(r[2]), float(r[3])])
    per[r[1].strip()].append((src(key), key, np.hypot(*e)))
for p, v in per.items():
    bysrc = collections.defaultdict(list)
    for s_, k, e in v: bysrc[s_].append(e)
    print(p, len(v), "clicks, median %.1f px;" % np.median([e for *_, e in v]), "  ".join(f"{s_[:12]}:{np.median(e):.0f}({len(e)})" for s_, e in sorted(bysrc.items(), key=lambda x: -np.median(x[1]))[:10]))
