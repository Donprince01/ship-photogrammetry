"""Bring the automatic camera remarks in the points tool in line with the BA12 overlays (2026-12-19).
Only these remarks are touched; every other remark (the user's, folder remarks, 'camera wrong') stays.
usage: refresh_remarks.py [--write]"""
import sys, csv, json, re, ntpath, shutil
from pathlib import Path
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry/work-rs-data2/points_tool")
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry")
import points_tool as T
import tools_ba_cams as B
WRITE = "--write" in sys.argv
GUESS, NOMESH, CHECK = "no BA camera (guessed mesh)", "no mesh overlay", "check camera (high click error)"
norm = lambda k: re.sub(r"[^\x00-\x7f]", "_", k.casefold())
photos, _ = T.catalog()
bykey = {norm(k): k for k in photos}
ba = {}
for r in csv.DictReader(open("work-rs-data2/control-mesh-ba12/ba-cameras.csv", encoding="utf-8")):
    k = bykey.get(norm(ntpath.basename(r["image"])))
    if k: ba[k] = r
# overlay files: fix names the tool cannot find (non-ASCII letters saved as '_' or as mojibake)
renders = {p.name[:-4]: p for p in T.RENDERS.glob("*.png")}
fixes = []
for k in photos:
    if (T.RENDERS / f"{k}.png").is_file():
        continue
    cand = T.RENDERS / f"{norm(k)}.png"
    if cand.is_file():
        fixes.append((cand, T.RENDERS / f"{k}.png"))
moji = [p for name, p in renders.items() if name not in photos and "Ã" in name]
print("overlay fixes:", [(a.name, b.name) for a, b in fixes], "| garbled names to remove:", [p.name for p in moji])
has_render = lambda k: (T.RENDERS / f"{k}.png").is_file() or any(b.name == f"{k}.png" for _, b in fixes)
s = json.load(open(T.SETTINGS, encoding="utf-8"))
rem = {k: T.split_remarks(v) for k, v in s["image_remarks"].items()}
changes = {}
for k in photos:
    r = ba.get(k)
    ok = r is not None and r["status"] == "ok"
    want = {GUESS: (not ok) and has_render(k), NOMESH: not has_render(k),
            CHECK: ok and (float(r["err_after"]) > 8 or (r["ties"] == "0" and float(r["err_after"]) > 5))}
    cur = rem.get(k, [])
    new = [x for x in cur if x not in want or want[x]] + [x for x, w in want.items() if w and x not in cur]
    if new != cur:
        changes[k] = (cur, new)
        rem[k] = new
for k, (a, b) in sorted(changes.items()):
    print(f"{k[:58]:58s} - {sorted(set(a) - set(b))}  + {sorted(set(b) - set(a))}")
print(len(changes), "photos change;", {x: sum(x in v for v in rem.values()) for x in (GUESS, NOMESH, CHECK)})
if WRITE:
    for a, b in fixes:
        shutil.copyfile(a, b)
    for p in moji:
        p.unlink()
    s["image_remarks"] = rem
    tmp = T.SETTINGS.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8"); tmp.replace(T.SETTINGS)
    print("written")
