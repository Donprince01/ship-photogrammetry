"""Check a by_angle build: aligned images per folder, control point fit, and whether each camera sits on the
side of the ship its folder says.

    python tools_angle_check.py <tag>

Frame from the control points of this build: bow = direction from the stern points (3, 4) to the helideck (2, 23),
up = helideck normal, starboard = bow x up... sign fixed with point 0 (user: point 0 on the right side, point 5 left).
"""
import collections, csv, math, re, sys
from pathlib import Path
import numpy as np
from tools_gcp_from_hull import read_cam
from tools_save_analyse import Pmat, robust
from tools_auto_cp import imread_u

W = Path(__file__).parent.resolve() / "work-rs-data2"
SRC, OUT = W / "by_angle", W / "by_angle_build"
SECT = ["bow", "stbd_bow", "stbd", "stbd_stern", "stern", "port_stern", "port", "port_bow"]


def main(tag):
    # only XMPs RealityScan exported (aligned cameras); my start-position files have no distortion element
    cams = {x.stem.lower(): (x, read_cam(x)) for x in (OUT / f"{tag}_cams").rglob("*.xmp")
            if "DistortionCoeficients" in x.read_text(encoding="utf-8")}
    folder = {p.stem.lower(): p.parent.name for p in SRC.rglob("*.jpg") if p.parent.name not in ("_doubles", "unplaced")}
    print("aligned in the selected component, per folder:")
    tot = collections.Counter(folder.values()); al = collections.Counter(folder[k] for k in cams if k in folder)
    for f in sorted(tot): print(f"  {f:28s} {al[f]:4d} / {tot[f]}")
    print(f"  {'total':28s} {sum(al.values()):4d} / {sum(tot.values())}")
    size = {}
    obs = collections.defaultdict(list)
    for l in open(SRC / f"{tag}_cp.csv", encoding="utf-8"):
        q = [s.strip() for s in l.split(",")]
        k = Path(q[0]).stem.lower()
        if k not in cams or cams[k][1] is None: continue
        if k not in size: size[k] = imread_u(q[0]).shape[:2]
        h, w = size[k]; c = cams[k][1]
        obs[q[1]].append((k, float(q[2]), float(q[3]), c, w, h, Pmat(c, w, h)))
    X, rep = {}, []
    for p, o in sorted(obs.items(), key=lambda t: int(t[0].split()[-1])):
        if len(o) < 2: continue
        x, e = robust(o); X[p] = x
        rep.append((p, len(o), float(np.median(e)), int((e <= 3).sum())))
    allc = sum(r[1] for r in rep); within = sum(r[3] for r in rep)
    print(f"control points: {len(rep)} points, {allc} clicks on aligned images, {within} within 3 px, "
          f"median of medians {np.median([r[2] for r in rep]):.1f} px")
    print("  " + "  ".join(f"{p.split()[-1]}:{m:.1f}" for p, n, m, k in rep))
    need = ["point 2", "point 23", "point 3", "point 4", "point 0", "point 5"]
    if not all(p in X for p in need):
        print("missing frame points:", [p for p in need if p not in X]); return
    deck = np.array([X[p] for p in ("point 2", "point 23", "point 44", "point 45", "point 46") if p in X])
    bow = (X["point 2"] + X["point 23"]) / 2 - (X["point 3"] + X["point 4"]) / 2
    L = np.linalg.norm(bow); bow /= L
    up = np.linalg.svd(deck - deck.mean(0))[2][2]
    up -= bow * (up @ bow); up /= np.linalg.norm(up)
    stb = np.cross(bow, up)
    if (X["point 0"] - X["point 5"]) @ stb < 0: stb = -stb         # point 0 is on starboard
    if np.cross(bow, stb) @ up < 0: up = -up                          # right-handed: bow x starboard = down? keep up above deck
    mid = (X["point 2"] + X["point 3"]) / 2
    cl = np.array([X[p] for p in X]); hgt = (cl - mid) @ up
    if np.median(hgt) < 0: up = -up                                   # most points (bridge, masts) above the deck plane
    print(f"stern(3/4) to helideck(2/23): {L:.2f} units; 0-5 beam {np.linalg.norm(X['point 0'] - X['point 5']):.2f}")
    bad, rows = [], []
    for k, (x, c) in cams.items():
        if c is None or k not in folder: continue
        d = c["C"] - mid
        a = math.degrees(math.atan2(d @ stb, d @ bow)) % 360
        s = SECT[int(((a + 22.5) % 360) // 45)]
        f = folder[k].lower(); hz = d @ up
        want = [n for n in SECT if f == n] or (["bow"] if f.startswith("bow_") else ["stern"] if f.startswith("stern_") else [])
        ok = not want or s in want or any(abs(SECT.index(s) - SECT.index(w_)) in (1, 7) for w_ in want)
        rows.append((k, folder[k], s, round(a), round(float(hz), 1), "ok" if ok else "WRONG SIDE"))
        if not ok: bad.append(rows[-1])
    with open(OUT / f"{tag}_side_check.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([("image", "your folder", "camera sector", "azimuth deg", "height", "check")] + sorted(rows, key=lambda r: (r[1], r[0])))
    print(f"side check: {len(rows) - len(bad)} ok, {len(bad)} on a different side than their folder (adjacent sector counts as ok)")
    for r in sorted(bad, key=lambda r: (r[1], r[0]))[:40]: print("  ", r)


if __name__ == "__main__":
    main(*sys.argv[1:])
