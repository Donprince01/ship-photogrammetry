"""Clean the control point clicks of an analysed save (tools_save_analyse.py output).

    python tools_cp_clean.py <save-name> <tag> [drop-point-numbers] [validated-point-numbers]

- Images that are in the project twice (input/... and aerial_reardeck_all or onboard_bow_all):
  the input/ copy is kept; clicks on the other copy move to the input/ copy (if the input/ copy
  has no click for that point; otherwise the one closer to the triangulated point is kept).
  The other copies are listed in <tag>_out/duplicates.txt (to switch off in RealityScan).
- Points given as drop list are removed completely (clicked on different objects).
- Single bad clicks: a click whose reprojection error is > 10 px and > 3x (+5 px) the median
  error of that image over all points is removed (a whole image/shot that is off keeps its
  clicks: then its camera is wrong, not the click).
Writes <tag>_out/cp_clean.csv (path, point, x, y) and cp_clean_log.txt.
"""
import collections
import csv
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import tools_save_analyse as T
from tools_gcp_from_hull import read_cam

W = T.W.resolve()


def main(save, tag, drop="", validated=""):
    out = T.G / f"{tag}_out"
    drop = {f"point {d.strip()}" for d in drop.split(",") if d.strip()}
    validated = {f"point {d.strip()}" for d in validated.split(",") if d.strip()}     # validated by the user: never remove clicks
    t = (T.G / f"{save}.rsproj").read_text(encoding="utf-8")
    files = [(T.G / f.replace("\\", "/")).resolve() for f in re.findall(r'<input [^>]*?fileName="([^"]*)"', t)]
    by_name = collections.defaultdict(list)
    for f in files:
        by_name[f.name].append(f)
    canon, dups = {}, []
    for name, fs in by_name.items():
        keep = next((f for f in fs if "/input/" in f.as_posix()), fs[0])
        for f in fs:
            canon[f.as_posix().lower()] = keep
            if f != keep:
                dups.append(f)
    (out / "duplicates.txt").write_text("\n".join(str(f).replace("/", "\\") for f in dups) + "\n", encoding="utf-8")

    cams = {}
    for x in (out / "cams").rglob("*.xmp"):
        c = read_cam(x)
        if c and c["f"] * 36 < 150:
            cams[(W / x.relative_to(out / "cams")).with_suffix(".jpg").as_posix().lower()] = c

    M = collections.defaultdict(list)
    for r in csv.reader(open(out / "cp_measurements.csv", encoding="utf-8")):
        M[r[1].strip()].append((Path(r[0].strip()).resolve(), float(r[2]), float(r[3])))

    log, size = [], {}

    def wh(p):
        if p not in size:
            size[p] = Image.open(p).size
        return size[p]

    # pass 1: reprojection error of every aligned click (own camera, i.e. before merging copies)
    err = {}
    for name, ms in M.items():
        obs, keys = [], []
        for i, (p, u, v) in enumerate(ms):
            c = cams.get(p.as_posix().lower())
            if c is None:
                continue
            w, h = wh(p)
            obs.append((p.stem, u, v, c, w, h, T.Pmat(c, w, h)))
            keys.append(i)
        if len(obs) >= 3:
            _, e = T.robust(obs, tol=8.0)
            for i, ee in zip(keys, e):
                err[(name, i)] = float(ee)
    per_img = collections.defaultdict(list)
    for (name, i), e in err.items():
        per_img[M[name][i][0]].append(min(e, 1e4))
    img_med = {p: float(np.median(v)) for p, v in per_img.items()}

    rows = []
    for name, ms in sorted(M.items()):
        if name in drop:
            log.append(f"{name}: dropped completely ({len(ms)} clicks)")
            continue
        chosen = {}
        for i, (p, u, v) in enumerate(ms):
            e = err.get((name, i))
            twin = len(by_name[p.name]) > 1          # camera of a duplicated image is unreliable: don't judge
            photo = not re.search(r"_\d{4}$", p.stem)   # single photo: its camera is less sure than the click
            if e is not None and name not in validated and not twin and not photo and e > 10 and e > 3 * img_med[p] + 5:
                log.append(f"{name}: removed click on {p.name} ({e:.0f} px off; image median {img_med[p]:.1f})")
                continue
            k = canon.get(p.as_posix().lower(), p)
            if k in chosen:
                old = chosen[k]
                if (e if e is not None else 1e9) < (old[3] if old[3] is not None else 1e9):
                    chosen[k] = (u, v, p, e)
                log.append(f"{name}: two clicks on the same picture {k.name}, kept the better one")
            else:
                chosen[k] = (u, v, p, e)
        for k, (u, v, p, e) in chosen.items():
            if k != p:
                log.append(f"{name}: click moved from duplicate {p.parent.name}/{p.name} to input copy")
            rows.append((str(k).replace("/", "\\"), name, u, v))
    with open(out / "cp_clean.csv", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"{r[0]}, {r[1]}, {r[2]:.2f}, {r[3]:.2f}\n")
    (out / "cp_clean_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print(f"{len(dups)} duplicate images; {sum(map(len, M.values()))} clicks -> {len(rows)}; "
          f"{len(M) - len(drop & set(M))} points")
    for l in log:
        if "removed" in l or "dropped" in l:
            print(" ", l)


if __name__ == "__main__":
    main(*sys.argv[1:])
