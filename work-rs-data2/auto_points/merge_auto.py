"""Merge automatic control point CSVs (tools_auto_points.py) into one file, dropping near-duplicates (8 cm) and
renumbering 'auto N'. usage: merge_auto.py out.csv in1.csv [in2.csv ...]"""
import sys, csv, numpy as np
out, ins = sys.argv[1], sys.argv[2:]
rows = []
for f in ins:
    rows += list(csv.DictReader(open(f, encoding="utf-8")))
rows.sort(key=lambda r: (float(r["sigma_cm"]), -int(r["views"])))
keep, P = [], []
for r in rows:
    x = np.array([float(r[k]) for k in "xyz"])
    if all(np.linalg.norm(x - q) > 0.08 for q in P):
        keep.append(r); P.append(x)
keep.sort(key=lambda r: (r["region"], float(r["x"])))
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(keep[0].keys()))
    w.writeheader()
    for k, r in enumerate(keep):
        r["point"] = f"auto {k}"
        w.writerow(r)
print(f"{len(keep)} points from {len(rows)} -> {out}")
