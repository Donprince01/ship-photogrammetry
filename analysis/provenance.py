import csv, ntpath, re, sys, glob, collections, numpy as np
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry")
import tools_ba_cams as B
X, pose = B.load("work-rs-data2/control-mesh-ba12")
def load(p):
    out = []
    for r in csv.reader(open(p, encoding="utf-8-sig")):
        if len(r) >= 4 and r[1].strip().startswith("point "):
            try: out.append((ntpath.basename(r[0]).casefold(), r[1].strip(), float(r[2]), float(r[3])))
            except ValueError: pass
    return out
auto = collections.defaultdict(list)
for p in glob.glob("work-rs-data2/points_tool/clicks_auto_*.csv"):
    for img, lab, u, v in load(p): auto[(img, lab)].append((u, v))
def is_auto(img, lab, u, v): return any(abs(a - u) < 0.6 and abs(b - v) < 0.6 for a, b in auto.get((img, lab), []))
seg = re.compile(r"2wvuv9ymxco_s00(5_00(1[2-9]|2[0-6])|1_00(5[89]|6[0-5]))")
for lab in sys.argv[1:]:
    st = collections.defaultdict(list)
    for img, l, u, v in load("work-rs-data2/points_tool/clicks_manual.csv"):
        if l != lab: continue
        kind = "auto" if is_auto(img, l, u, v) else "user"
        grp = "2wv bad stretch" if seg.match(img) else "other"
        e = np.linalg.norm(B.project(pose[img], X[lab]) - [u, v]) if img in pose else np.nan
        st[(kind, grp)].append(e)
    print(lab, "BA12", np.round(X[lab], 2), " ".join(f"{k}/{g}: n={len(v)} med={np.nanmedian(v):.1f}px p90={np.nanpercentile(v, 90):.1f}" for (k, g), v in sorted(st.items()) if len(v)))
