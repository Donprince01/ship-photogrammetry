"""Start positions (RealityScan XMP pose priors, "initial" = may move) for the angle-sorted images.

    python tools_angle_priors.py <ref-tag> [max_err_px]

Frame = the gcp_curate3 XMP frame: z points DOWN (hull letters have larger z than the helideck), bow = -y
(helideck forward), so up = -z and starboard = +x (point 0, the user's right side).
Per image in work-rs-data2/by_angle (not _doubles / unplaced):
  - "ref": the <ref-tag> camera (gcp_curate3/<ref-tag>_out/cams) when its clicks fit (median <= max_err px, or no
    clicks) and it sits in or next to the sector of the user's folder; position, rotation and focal length.
  - "folder": otherwise a camera placed in the folder's sector, at the median distance and height of that
    folder's ref cameras, looking at the ship; on-deck folders: on the bow / stern deck facing fore or aft.
Writes <image>.xmp next to each image and by_angle/<ref-tag>_priors.csv.
"""
import collections, csv, math, re, sys
from pathlib import Path
import numpy as np
from tools_gcp_from_hull import read_cam

W = Path(__file__).parent.resolve() / "work-rs-data2"
SRC, G = W / "by_angle", W / "gcp_curate3"
SECT = ["bow", "stbd_bow", "stbd", "stbd_stern", "stern", "port_stern", "port", "port_bow"]
BOW, STB, UP = np.array([0, -1.0, 0]), np.array([1.0, 0, 0]), np.array([0, 0, -1.0])   # z points DOWN
XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description xcr:Version="3" xcr:PosePrior="initial" xcr:Coordinates="absolute"{lens}
       xcr:InTexturing="1" xcr:InMeshing="1" xmlns:xcr="http://www.capturingreality.com/ns/xcr/1.1#">
      <xcr:Rotation>{R}</xcr:Rotation>
      <xcr:Position>{C}</xcr:Position>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
"""
LENS = '\n       xcr:FocalLength35mm="{f35}" xcr:CalibrationPrior="initial"'


def look(C, T):
    f = T - C; f /= np.linalg.norm(f)
    r = np.cross(f, UP); r /= np.linalg.norm(r)
    return np.array([r, np.cross(f, r), f])          # rows: camera x (right), y (down), z (forward)


def sector_of(d):
    a = math.degrees(math.atan2(d @ STB, d @ BOW)) % 360
    return SECT[int(((a + 22.5) % 360) // 45)], a


def main(ref, max_err="8"):
    max_err = float(max_err)
    X = {}
    for l in (G / f"{ref}_out/report.txt").read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*(point \d+)\s.*X \[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", l)
        if m: X[m[1]] = np.array([float(m[2]), float(m[3]), float(m[4])])
    c0 = np.mean(list(X.values()), axis=0); deck = X["point 2"][2]; c0[2] = deck
    err = collections.defaultdict(list)
    for r in csv.DictReader(open(G / f"{ref}_out/cp_report.csv", encoding="utf-8")):
        if r["err_px"]: err[r["image"].split(":")[-1].lower()].append(float(r["err_px"]))
    cams = {}
    for x in (G / f"{ref}_out/cams").rglob("*.xmp"):
        c = read_cam(x)
        if c is not None: cams.setdefault(x.stem.lower(), c)
    imgs = [p for p in sorted(SRC.rglob("*.jpg")) if p.parent.name not in ("_doubles", "unplaced")]
    used, rows = {}, []
    for p in imgs:                                     # pass 1: reference poses that agree with the folder
        k, f = p.stem.lower(), p.parent.name.lower()
        c = cams.get(k)
        if c is None or np.linalg.norm(c["C"] - c0) > 2000: continue
        e = err.get(k, [])
        if e and np.median(e) > max_err: continue
        s, _ = sector_of(c["C"] - c0)
        if f in SECT and abs(SECT.index(s) - SECT.index(f)) not in (0, 1, 7): continue
        if f.startswith(("bow_", "stern_")) and np.linalg.norm((c["C"] - c0)[:2]) > 60: continue
        used[p] = c
    dist = collections.defaultdict(list)
    for p, c in used.items():
        d = c["C"] - c0; dist[p.parent.name.lower()].append((np.linalg.norm(d[:2]), float(d @ UP)))
    for p in imgs:
        f = p.parent.name.lower()
        if p in used:
            c = used[p]; R, C, how = c["R"], c["C"], "ref"; f35 = c["f"] * 36
        else:
            f35 = None; how = "folder"
            fwd = "forward" in f
            if f.startswith("bow_"):        # on the deck behind the helideck, or on the helideck looking aft
                C = np.array([0, X["point 2"][1] + (18 if fwd else -10), deck]) + UP * (8 if fwd else 2)
                T = np.array([0, X["point 2"][1] - (12 if fwd else -35), deck]) + UP * (0 if fwd else 6)
            elif f.startswith("stern_"):    # aft working deck (forward view) or above it looking aft
                C = np.array([0, c0[1] + (45 if fwd else 15), deck]) + UP * (3 if fwd else 10)
                T = np.array([0, c0[1] + (0 if fwd else 60), deck]) + UP * (8 if fwd else 0)
            else:
                a = math.radians(SECT.index(f) * 45)
                hd = math.cos(a) * BOW + math.sin(a) * STB
                dd = dist.get(f) or [v for vs in dist.values() for v in vs]
                D = float(np.median([v[0] for v in dd])); H = float(np.median([v[1] for v in dd]))
                C = c0 + D * hd + H * UP; T = c0 + 5 * UP
            R = look(C, T)
        lens = LENS.format(f35=f"{f35:.3f}") if f35 else ""
        p.with_suffix(".xmp").write_text(XMP.format(lens=lens, R=" ".join(f"{v:.9f}" for v in np.ravel(R)),
                                                    C=" ".join(f"{v:.6f}" for v in C)), encoding="utf-8")
        rows.append((p.parent.name, p.name, how, *np.round(C, 2)))
    with open(SRC / f"{ref}_priors.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([("folder", "image", "from", "x", "y", "z")] + rows)
    cnt = collections.Counter((r[0], r[2]) for r in rows)
    for f in sorted({r[0] for r in rows}):
        print(f"{f:28s} ref {cnt[(f, 'ref')]:4d}  folder {cnt[(f, 'folder')]:4d}")


if __name__ == "__main__":
    main(*sys.argv[1:])
