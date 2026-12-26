"""Merge clicks_auto_27_28.csv and clicks_auto_22.csv into clicks_manual.csv (points tool must be closed).
For every image in an auto file, its auto points replace the same points in clicks_manual; all other clicks stay.
A backup of clicks_manual.csv is written first."""
import csv
import ntpath
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN = HERE / "clicks_manual.csv"
import sys
AUTO = [HERE / a for a in sys.argv[1:]]   # e.g. python merge_auto.py clicks_auto_s299.csv
if not AUTO:
    sys.exit("name the auto file(s) to merge")


def key(p):
    return ntpath.basename(p).casefold()


def read(p):
    with p.open(newline="", encoding="utf-8-sig") as f:
        return [(r[0], r[1].strip(), float(r[2]), float(r[3])) for r in csv.reader(f, skipinitialspace=True) if len(r) >= 4]


rows = read(MAIN)
backup = HERE / f"clicks_manual_before_merge_{time.strftime('%Y%m%d_%H%M%S')}.csv"
shutil.copy2(MAIN, backup)
clicks = {(key(p), l): (p, u, v) for p, l, u, v in rows}
paths = {key(p): p for p, l, u, v in rows}
replaced = added = 0
for a in AUTO:
    for p, l, u, v in read(a):
        k = (key(p), l)
        if k in clicks:
            replaced += 1
        else:
            added += 1
        clicks[k] = (paths.get(key(p), p), u, v)
tmp = MAIN.with_suffix(".merge.tmp")
with tmp.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    for (k, l) in sorted(clicks):
        p, u, v = clicks[(k, l)]
        w.writerow((p, l, f"{u:.2f}", f"{v:.2f}"))
tmp.replace(MAIN)
print(f"backup {backup.name}; {len(rows)} rows before, {len(clicks)} after; {replaced} replaced, {added} added")
