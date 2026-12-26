"""Quick stats of a new automatic point file from its own columns (dist_cm = signed distance to the seeding run's surface)."""
import sys, csv, numpy as np
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
d = np.array([float(r["dist_cm"]) for r in rows]); reg = np.array([r["region"] for r in rows])
for k in ("views", "scenes", "rms_px", "sigma_cm", "loso_cm", "angle_deg"):
    v = np.array([float(r[k]) for r in rows]); print(f"{k:9s} median {np.median(v):6.2f}  p10 {np.percentile(v,10):6.2f}  p90 {np.percentile(v,90):6.2f}")
print(f"all {len(rows)}: |dist| median {np.median(abs(d)):.1f} cm, p90 {np.percentile(abs(d),90):.1f}, signed median {np.median(d):+.1f}, >10 cm: {(abs(d)>10).sum()}, >20 cm: {(abs(d)>20).sum()}")
for g in sorted(set(reg)):
    s = reg == g
    print(f"  {g:14s} n {s.sum():3d}  |dist| median {np.median(abs(d[s])):5.1f}  p90 {np.percentile(abs(d[s]),90):5.1f}  signed {np.median(d[s]):+5.1f}  max {abs(d[s]).max():5.1f}")
