import collections, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"C:\Projects\Turva-Photogrammetry")
import tools_cp_crossref as X_, tools_save_analyse as T
from tools_gcp_from_hull import read_cam

G = T.G.resolve(); out = G / "t4_out"
t = (G / "t4_copy.rsproj").read_text(encoding="utf-8")
files = [(G / f.replace("\\", "/")).resolve() for f in re.findall(r'<input [^>]*?fileName="([^"]*)"', t)]
names = collections.Counter(f.name for f in files)
usable = {f.as_posix().lower(): f for f in files if names[f.name] == 1 or "/input/" in f.as_posix()}
cams = {}
for x in (out / "cams").rglob("*.xmp"):
    c = read_cam(x); k = (X_.W / x.relative_to(out / "cams")).with_suffix(".jpg").as_posix().lower()
    if c and k in usable: cams[k] = c
clk = collections.defaultdict(set)
for l in open(G / sys.argv[1], encoding="utf-8"):
    p = [q.strip() for q in l.split(",")]
    clk[p[1]].add(Path(p[0]).resolve().as_posix().lower())
X5 = np.array([-8.47, -18.5, 12.0]); X0 = np.array([9.17, -18.09, 11.46])
for pt, X, n in [("point 5", X5, X5 - X0), ("point 0", X0, X0 - X5)]:
    n = n / np.linalg.norm(n); st = collections.Counter()
    for k, c in cams.items():
        d = (c["C"] - X) / np.linalg.norm(c["C"] - X); a = np.degrees(np.arccos(d @ n))
        if a <= 60 and (c["R"] @ (X - c["C"]))[2] > 0:
            shot = re.sub(r"_\d{4}$", "", usable[k].stem)
            st[(shot, "clicked" if k in clk[pt] else "open")] += 1
    print(pt, "aligned views within 60 deg: clicked", sum(v for (s, w), v in st.items() if w == "clicked"),
          "open", sum(v for (s, w), v in st.items() if w == "open"))
    for shot in sorted({s for s, _ in st}):
        print("   ", shot.ljust(45), "clicked", st[(shot, "clicked")], " open", st[(shot, "open")])
