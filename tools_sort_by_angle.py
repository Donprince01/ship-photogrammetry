"""Sort the project's images into folders by the angle they see the ship from, for a fresh build.

    python tools_sort_by_angle.py <tag> <project.rsproj> <cams-dir> <cp.csv> <dest-dir>

Ship frame (XMP): -y to the bow (helideck at y~-32 is forward), -x to starboard, +z up.
A camera's angle comes from its aligned pose when its clicks fit (median <= 20 px); otherwise it is
guessed from which side the clicked points are on. Images switched off as duplicates are left out.
Copies images (the originals stay where the user's projects expect them), writes
<dest>/<tag>_cp.csv with the clicks re-pointed to the copies and <dest>/<tag>_sort.csv (image, folder, how).
"""
import collections, csv, math, re, shutil, sys
from pathlib import Path
import numpy as np
import tools_cp_crossref as X_
import tools_save_analyse as T
from tools_gcp_from_hull import read_cam
from tools_auto_cp import imread_u

SECT = ["bow", "stbd_bow", "stbd", "stbd_stern", "stern", "port_stern", "port", "port_bow"]


def sector(dx, dy):
    a = math.degrees(math.atan2(-dx, -dy)) % 360      # bow is -y (helideck forward), starboard -x; 0 = ahead, 90 = starboard
    return SECT[int(((a + 22.5) % 360) // 45)]


def main(tag, proj, cams, cp_csv, dest):
    G = T.G.resolve(); dest = Path(dest).resolve(); cams = Path(cams)
    t = Path(proj).read_text(encoding="utf-8")
    files = [(Path(proj).parent / f.replace("\\", "/")).resolve() for f in re.findall(r'<input fileName="([^"]*)"', t)]
    dups = {l.strip().lower() for l in (G / "copy3fix2_out/duplicates.txt").read_text(encoding="utf-8").splitlines() if l.strip()}
    imgs = [f for f in files if str(f).lower() not in dups]
    # 3D points and clicks
    X = {}
    for l in (G / "t8_out/report.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*(point \d+)\s.*X \[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", l)
        if m: X[m[1]] = np.array([float(m[2]), float(m[3]), float(m[4])])
    c0 = np.mean(list(X.values()), axis=0); c0[2] = X["point 2"][2]          # ship centre at deck height
    clicks = collections.defaultdict(list); rows = []
    for l in open(cp_csv, encoding="utf-8"):
        q = [s.strip() for s in l.split(",")]
        if len(q) >= 4:
            rows.append(q); clicks[str(Path(q[0]).resolve()).lower()].append((q[1], float(q[2]), float(q[3])))
    out, newpath = [], {}
    for f in imgs:
        k = str(f).lower(); how, folder = "", "unplaced"
        x = cams / f.relative_to(T.W).with_suffix(".xmp")
        c = read_cam(x) if x.exists() else None
        if c is not None and clicks[k]:
            I = imread_u(str(f)); h, w = I.shape[:2]; K = X_.K_of(c, w, h)
            e = [np.hypot(*(np.array(X_.proj(c, K, X[p])[0]) - (u, v))) for p, u, v in clicks[k] if p in X]
            if not e or np.median(e) > 20: c = None
        if c is not None:
            d = c["C"] - c0; el = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
            inside = abs(c["C"][0]) < 9 and -50 < c["C"][1] < 50
            if inside:      # on board below ~3 m over the helideck, otherwise a drone above the ship
                folder = "onboard" if c["C"][2] < X["point 2"][2] + 3 else "above_deck"
            else:
                folder = ("aerial_" if el > 40 else "") + sector(d[0], d[1])
            how = "pose"
        elif clicks[k]:
            P = np.array([X[p] for p, _, _ in clicks[k] if p in X])
            if len(P):
                side = np.mean(np.sign(P[:, 0]) * (abs(P[:, 0]) > 4))
                dy = P[:, 1].mean()
                folder = sector(side * 3 if abs(side) > 0.3 else 0, dy + (1 if abs(side) <= 0.3 and dy >= 0 else 0))
                if abs(side) <= 0.3 and abs(dy) < 15: folder = "unplaced"
                how = "clicks"
        name = f.name
        dst = dest / folder / name
        n = 1
        while dst.exists() and str(dst).lower() in {str(v).lower() for v in newpath.values()}:
            dst = dest / folder / f"{f.stem}_{n}{f.suffix}"; n += 1
        newpath[k] = dst
        out.append((str(f), folder, how))
    for f, folder, how in out:
        dst = newpath[f.lower()]; dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists(): shutil.copy2(f, dst)
    with open(dest / f"{tag}_sort.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([("image", "folder", "how")] + out)
    kept = [r for r in rows if str(Path(r[0]).resolve()).lower() in newpath]
    (dest / f"{tag}_cp.csv").write_text("".join(f"{newpath[str(Path(r[0]).resolve()).lower()]}, {r[1]}, {r[2]}, {r[3]}\n"
                                                for r in kept), encoding="utf-8")
    cnt = collections.Counter((fo, h) for _, fo, h in out)
    for fo in sorted({fo for fo, _ in cnt}):
        print(f"{fo:18s} pose {cnt[(fo, 'pose')]:4d}  clicks {cnt[(fo, 'clicks')]:4d}  none {cnt[(fo, '')]:4d}")
    print(len(out), "images,", len(kept), "of", len(rows), "clicks kept")


if __name__ == "__main__":
    main(*sys.argv[1:])
