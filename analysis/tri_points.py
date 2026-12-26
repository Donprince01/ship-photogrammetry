"""Triangulate control points from the user's clicks with the BA12 cameras (fixed), robustly; write an overrides CSV.
usage: tri_points.py out.csv 57 87"""
import sys, csv, ntpath, numpy as np
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
rows = list(csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")))
ba = {r["point"]: r for r in csv.DictReader(open(f"{BA}/ba-points.csv", encoding="utf-8"))}
out = []
for n in sys.argv[2:]:
    lab = f"point {n}"
    rays = [ray_click(ntpath.basename(r[0]).casefold(), float(r[2]), float(r[3])) for r in rows
            if len(r) >= 4 and r[1].strip() == lab and ntpath.basename(r[0]).casefold() in seed]
    nall = sum(1 for r in rows if len(r) >= 4 and r[1].strip() == lab)
    X, e = tri(rays)
    good = e < 15
    X, e2 = tri([r for r, g in zip(rays, good) if g], X0=X)
    old = ba.get(lab)
    d = f"; BA12 had {float(old['x']):.3f} {float(old['y']):.3f} {float(old['z']):.3f} ({np.linalg.norm(X - np.array([float(old[k]) for k in 'xyz'])) * 100:.0f} cm away)" if old else "; new point"
    print(f"{lab}: {np.round(X, 3)}  clicks {nall} ({len(rays)} with a BA camera, {good.sum()} within 15 px), median {np.median(e2):.1f} px{d}")
    out.append(dict(point=lab, x=f"{X[0]:.4f}", y=f"{X[1]:.4f}", z=f"{X[2]:.4f}", clicks=nall, used=int(good.sum()), median_px=f"{np.median(e2):.1f}",
                    note="split of point 57 (2026-12-19); triangulated with BA12 cameras fixed"))
with open(sys.argv[1], "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print("wrote", sys.argv[1])
