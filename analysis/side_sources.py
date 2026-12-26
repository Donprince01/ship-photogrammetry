"""Which photo sources see the midship hull points on each side? usage: side_sources.py auto.csv"""
import sys, csv, re, collections, numpy as np
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
def src(name): m = re.match(r"(.+?)_s\d{3}_\d{4}\.", name); return m.group(1) if m else name.rsplit(".", 1)[0]
for side, sgn in (("port", 1), ("stbd", -1)):
    c = collections.Counter(); n = 0
    for r in rows:
        x, y, z = float(r["x"]), float(r["y"]), float(r["z"])
        if 40 <= x < 65 and sgn * y > 7 and z < 11:
            n += 1
            for s in {src(o.split("@")[0]) for o in r["obs"].split(";")}: c[s] += 1
    print(f"{side}: {n} midship hull points; sources seen in most points: " + ", ".join(f"{s} {k}" for s, k in c.most_common(12)))
