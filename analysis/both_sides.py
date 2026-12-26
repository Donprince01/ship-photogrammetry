"""Photos that see outer points (|y| > 7.5) on BOTH sides between x 35 and 75 (auto points), and CP clicks on both 1 and 6 / 0 and 5 / 55 and 56."""
import csv, collections, sys, numpy as np
sys.path.insert(0, ".")
from tools_sil_eval import read_cameras
cams = {c["name"].casefold(): c for c in read_cameras("work-rs-data2/control-mesh-ba12")}
rows = list(csv.DictReader(open("work-rs-data2/auto_points/auto_all25.csv", encoding="utf-8")))
seen = collections.defaultdict(lambda: [0, 0])
for r in rows:
    x, y = float(r["x"]), float(r["y"])
    if 35 <= x <= 75 and abs(y) > 7.5:
        for o in r["obs"].split(";"): seen[o.split("@")[0]][0 if y > 0 else 1] += 1
both = {n: v for n, v in seen.items() if min(v) > 0}
print(f"photos with outer midship auto points on both sides: {len(both)}")
for n, v in sorted(both.items(), key=lambda kv: -min(kv[1]))[:25]:
    c = cams[n.casefold()]; C = -c["R"].T @ c["t"]
    print(f"   {n:60s} port {v[0]:3d} stbd {v[1]:3d}   cam ({C[0]:6.1f} {C[1]:6.1f} {C[2]:6.1f})")
clk = collections.defaultdict(set)
for r in csv.reader(open("work-rs-data2/clicks_v12.csv", encoding="utf-8")):
    if len(r) >= 4: clk[r[0].replace("\\", "/").rsplit("/", 1)[-1]].add(r[1].split()[-1])
for a, b in (("1", "6"), ("0", "5"), ("55", "56"), ("19", "22"), ("17", "18")):
    ph = [n for n, s in clk.items() if a in s and b in s]
    print(f"CP {a} and {b} clicked in the same photo: {len(ph)}  {ph[:8]}")
