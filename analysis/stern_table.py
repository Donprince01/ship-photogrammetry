import csv, ntpath, re, sys, collections, numpy as np
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry")
import tools_ba_cams as B
X, pose = B.load("work-rs-data2/control-mesh-ba12")
ba = {ntpath.basename(r["image"]).casefold(): r for r in csv.DictReader(open("work-rs-data2/control-mesh-ba12/ba-cameras.csv", encoding="utf-8"))}
rows = list(csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")))
res = collections.defaultdict(dict)
for r in rows:
    if len(r) < 4 or r[1].strip() not in ("point 7", "point 8", "point 24"): continue
    k = ntpath.basename(r[0]).casefold()
    if k not in pose: continue
    e = B.project(pose[k], X[r[1].strip()]) - np.array([float(r[2]), float(r[3])])
    res[k][r[1].strip()[6:]] = e
mid = np.array([45.0, 0, 8])
out = []
for k, d in res.items():
    R, t, (w, h, f, cx, cy, kk) = pose[k]; C = -R.T @ t
    v = C - mid; az = np.degrees(np.arctan2(v[1], v[0]))       # 0 = dead ahead, +90 = port beam, 180 = astern
    dist = np.linalg.norm(v); hf = np.degrees(2 * np.arctan(w / 2 / f))
    worst = max(np.hypot(*e) for e in d.values())
    out.append((k, az, dist, hf, d, worst))
def fmt(d): return " ".join(f"{p}:{e[0]:+4.0f},{e[1]:+3.0f}" for p, e in sorted(d.items()))
print("photos with clicks on 7/8/24 and a BA12 camera:", len(out))
print("\n-- worst > 25 px --")
for k, az, dist, hf, d, worst in sorted(out, key=lambda x: x[1]):
    if worst > 25: print(f"{k[:44]:44s} az {az:6.0f}  dist {dist:5.0f} m  hfov {hf:5.1f}  {fmt(d)}")
print("\n-- port-side views (az 30..150) that fit (worst <= 12 px) --")
for k, az, dist, hf, d, worst in sorted(out, key=lambda x: x[1]):
    if worst <= 12 and 30 <= az <= 150: print(f"{k[:44]:44s} az {az:6.0f}  dist {dist:5.0f} m  hfov {hf:5.1f}  {fmt(d)}")
