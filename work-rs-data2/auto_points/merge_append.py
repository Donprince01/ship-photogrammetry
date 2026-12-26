"""Append new automatic points to an existing set, keeping the existing labels (so the same points stay held out):
candidates are deduped (8 cm) against the base, against an independent test set (10 cm, they must stay untrained) and
against each other, and numbered after the base. usage: merge_append.py out.csv base.csv --test test.csv new1.csv ..."""
import sys, csv, numpy as np
a = sys.argv[1:]
out, base = a[0], a[1]
test = a[a.index("--test") + 1] if "--test" in a else None
news = [x for x in a[2:] if x not in ("--test", test)]
B = list(csv.DictReader(open(base, encoding="utf-8")))
P = [np.array([float(r[k]) for k in "xyz"]) for r in B]
T = [np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(test, encoding="utf-8"))] if test else []
rows = [r for f in news for r in csv.DictReader(open(f, encoding="utf-8"))]
rows.sort(key=lambda r: (float(r["sigma_cm"]), -int(r["views"])))
keep, K = [], []
for r in rows:
    x = np.array([float(r[k]) for k in "xyz"])
    if all(np.linalg.norm(x - q) > 0.08 for q in P + K) and all(np.linalg.norm(x - q) > 0.10 for q in T):
        keep.append(r); K.append(x)
keep.sort(key=lambda r: (r["region"], float(r["x"])))
n0 = max(int(r["point"].split()[-1]) for r in B) + 1
fields = list(B[0].keys())
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    for r in B: w.writerow(r)
    for k, r in enumerate(keep):
        r["point"] = f"auto {n0 + k}"; w.writerow(r)
from collections import Counter
print(f"{len(B)} base + {len(keep)} new (of {len(rows)} candidates) -> {out}; new by region: {dict(Counter(r['region'] for r in keep))}")
