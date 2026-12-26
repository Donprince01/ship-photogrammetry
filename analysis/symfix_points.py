"""Apply --sym-fix (delta grid) to automatic-point CSVs: in.csv -> in_symfix.csv (same rows, y moved).
usage: symfix_points.py delta.npz a.csv [b.csv ...]"""
import sys, csv, numpy as np
sys.path.insert(0, ".")
import tools_shipsdf as T
fix = np.load(sys.argv[1])
for f in sys.argv[2:]:
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    P = np.array([[float(r[k]) for k in "xyz"] for r in rows]); Q = T.sym_fix_y(P, fix)
    for r, q in zip(rows, Q): r["y"] = f"{q[1]:.4f}"
    out = f[:-4] + "_symfix.csv"
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    mv = np.abs(Q[:, 1] - P[:, 1])
    print(f"{out}: {(mv > 0.01).sum()} of {len(P)} moved, max {mv.max() * 100:.1f} cm")
