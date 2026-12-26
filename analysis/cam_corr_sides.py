"""Mean learned camera corrections per photo source, for the sources that see the port / stbd midship hull."""
import sys, csv, re, collections, numpy as np
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
cols = [c for c in rows[0] if c not in ("image", "name", "photo")]
key = [c for c in rows[0] if c in ("image", "name", "photo")][0]
def src(name): m = re.match(r"(.+?)_s\d{3}_\d{4}\.", name); return m.group(1) if m else name.rsplit(".", 1)[0]
g = collections.defaultdict(list)
for r in rows: g[src(r[key])].append([float(r[c]) for c in cols])
print("source".ljust(42) + " n   " + " ".join(f"{c:>9s}" for c in cols))
for s in sys.argv[2].split(","):
    if s in g: a = np.array(g[s]); print(f"{s[:42]:42s} {len(a):3d} " + " ".join(f"{v:9.3f}" for v in a.mean(0)))
