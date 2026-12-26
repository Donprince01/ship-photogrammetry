"""Where do the 57 and 87 clicks fall along the 57-87 edge?  For each click with a BA12 camera: project the segment 57->87
into the photo, take the click's position along it (t: 0 = 57, 1 = 87) and its distance from it (px)."""
import csv, ntpath, sys, collections, numpy as np
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
def proj(key, X):
    R, t, (f, cx, cy, kk) = seed[key]; q = R @ X + t; a, b = q[0] / q[2], q[1] / q[2]; d = 1 + kk * (a * a + b * b)
    return np.array([f * a * d + cx, f * b * d + cy]), q[2], f
P = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open("work-rs-data2/shipsdf/cp_overrides_20261219b.csv", encoding="utf-8"))}
A, B = P["point 57"], P["point 87"]
auto = {(ntpath.basename(r[0]).casefold(), r[1].strip()) for r in csv.reader(open("work-rs-data2/points_tool/clicks_auto_87_88_89.csv", encoding="utf-8"))}
rows = []
for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")):
    if len(r) < 4 or r[1].strip() not in ("point 57", "point 87"): continue
    k = ntpath.basename(r[0]).casefold()
    if k not in seed or (k, r[1].strip()) in auto: continue
    uv = np.array([float(r[2]), float(r[3])])
    best = None
    for t in np.linspace(-0.6, 1.6, 221):
        p, z, f = proj(k, A + t * (B - A))
        if z <= 0: continue
        d = np.linalg.norm(p - uv)
        if best is None or d < best[1]: best = (t, d, z / f)
    ea = np.linalg.norm(proj(k, A)[0] - uv); eb = np.linalg.norm(proj(k, B)[0] - uv)
    rows.append((r[1].strip(), k, best[0], best[1], ea, eb, best[2], r[0]))
print("clicks with a BA12 camera:", collections.Counter(x[0] for x in rows))
h = collections.Counter()
for lab, k, t, d, ea, eb, mpx, _ in rows:
    if d < 12: h[(lab, round(t * 10) / 10)] += 1
for lab in ("point 57", "point 87"):
    print(lab, "clicks within 12 px of the edge line, by position along it (0 = 57, 1 = 87):")
    print("   ", "  ".join(f"{t:+.1f}:{n}" for (l, t), n in sorted(h.items()) if l == lab))
print("clicks > 15 px from BOTH 57 and 87:")
for lab, k, t, d, ea, eb, mpx, path in sorted(rows, key=lambda x: x[2]):
    if min(ea, eb) > 15: print(f"   {lab}  {k:45s} t {t:+.2f} ({t * np.linalg.norm(B - A):+.1f} m from 57)  off line {d:5.1f} px  to57 {ea:6.1f}  to87 {eb:6.1f}  {mpx * 100:.1f} cm/px")
np.save(f"{S}/between_57_87_rows.npy", np.array([(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]) for x in rows], dtype=object), allow_pickle=True)
