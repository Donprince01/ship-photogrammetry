"""Metashape Pro: one chunk per video shot, each aligned on its own and fitted to the Rhino control
point positions (markers), so different videos are never matched to each other.

    python tools_ms_pershot.py build  <out.psx> <rs-project.rsproj> <cp_measurements.csv> <gcp.csv>
    python tools_ms_pershot.py align  <out.psx>
    python tools_ms_pershot.py report <out.psx>

build : images from the RealityScan project, minus the user's set-aside images (by file name: by_angle/_doubles,
        by_angle/unplaced, any "DO NOT USE" folder), one copy per file name. Frames named <shot>_NNNN form one
        chunk per <shot> (>= 2 frames); every other image goes to the chunk "singles" (placed later from clicks).
        One lens per chunk (f, cx, cy, k1 free). Clicks become marker projections; gcp.csv = point,x,y,z,acc (m).
align : per video chunk: match, align, fit to the markers (needs >= 3 markers seen in >= 2 aligned frames),
        optimise, filter tie points, optimise again. Chunk label gets a suffix: " OK", " FEW MARKERS", " NOT ALIGNED".
report: per chunk: aligned frames, markers used, marker 3D error (median / max, mm) and click error (px).
"""
import collections
import re
import sys
from pathlib import Path

import Metashape

LOCAL = ('LOCAL_CS["Local Coordinates (m)",LOCAL_DATUM["Local Datum",0],'
         'UNIT["metre",1,AUTHORITY["EPSG","9001"]]]')
W = Path(__file__).parent / "work-rs-data2"


def image_list(rsproj):
    rsproj = Path(rsproj)
    skip_dirs = [W / "by_angle" / "_doubles", W / "by_angle" / "unplaced"] + \
                [d for d in W.rglob("*") if d.is_dir() and d.name.lower().replace("_", " ") == "do not use"]
    skip = {p.name.lower() for d in skip_dirs if d.exists() for p in d.rglob("*.jpg")}
    files, seen = [], set()
    if rsproj.is_dir():     # an image folder (e.g. by_angle): every jpg below it, set-aside folders left out
        cand = [str(p) for p in sorted(rsproj.rglob("*.jpg")) if not any(d in p.parents for d in skip_dirs)]
    else:
        cand = [str(rsproj.parent / f.replace("\\", "/")) for f in
                re.findall(r'<input [^>]*?fileName="([^"]*)"', rsproj.read_text(encoding="utf-8"))]
    for f in cand:
        if not f.lower().endswith(".jpg"):
            continue
        p = Path(f).resolve()
        if not p.exists() or p.name.lower() in skip or p.name.lower() in seen:
            continue
        seen.add(p.name.lower())
        files.append(p)
    return files


def add_markers(chunk, gcp_csv, clicks):
    by_name = {Path(c.photo.path).name.lower(): c for c in chunk.cameras}
    markers = {}
    for l in Path(gcp_csv).read_text(encoding="utf-8").splitlines():
        q = [v.strip() for v in l.split(",")]
        name, x, y, z = q[:4]
        acc = [float(a) for a in q[4:7]] if len(q) >= 7 else [float(q[4])] * 3   # per-axis accuracy allowed
        m = chunk.addMarker()
        m.label = name
        m.reference.location = Metashape.Vector([float(x), float(y), float(z)])
        m.reference.accuracy = Metashape.Vector(acc)
        m.reference.enabled = True
        markers[name] = m
    n = 0
    for img, pt, u, v in clicks:
        c = by_name.get(img)
        if c is not None and pt in markers:
            markers[pt].projections[c] = Metashape.Marker.Projection(Metashape.Vector([u, v]), True)
            n += 1
    for m in list(markers.values()):      # keep only markers clicked in this chunk
        if not m.projections.keys():
            chunk.remove([m])
    return n


def build(psx, rsproj, cp_csv, gcp_csv):
    files = image_list(rsproj)
    groups = collections.defaultdict(list)
    for p in files:
        m = re.match(r"(.+)_\d{4}$", p.stem)
        groups[m.group(1) if m else "singles"].append(p)
    for k in [k for k, v in groups.items() if k != "singles" and len(v) < 2]:
        groups["singles"] += groups.pop(k)
    clicks = []
    for l in Path(cp_csv).read_text(encoding="utf-8").splitlines():
        q = [v.strip() for v in l.split(",")]
        if len(q) >= 4:
            clicks.append((Path(q[0]).name.lower(), q[1], float(q[2]), float(q[3])))
    doc = Metashape.Document()
    doc.save(str(psx))
    for shot, paths in sorted(groups.items(), key=lambda kv: (kv[0] == "singles", kv[0])):
        chunk = doc.addChunk()
        chunk.label = shot
        chunk.crs = Metashape.CoordinateSystem(LOCAL)
        chunk.marker_crs = Metashape.CoordinateSystem(LOCAL)
        chunk.addPhotos([str(p) for p in sorted(paths)], load_reference=False)
        if shot != "singles":
            s = chunk.cameras[0].sensor
            for c in chunk.cameras:
                c.sensor = s
            for x in list(chunk.sensors):
                if x != s:
                    chunk.remove([x])
            s.label = shot
        for s in chunk.sensors:
            s.fixed_params = ["K2", "K3", "K4", "P1", "P2", "B1", "B2"]
        for c in chunk.cameras:
            c.reference.enabled = False
        for d, cams in groupby_dir([c for c in chunk.cameras if Path(c.photo.path + ".mask.png").exists()]).items():
            chunk.generateMasks(path=str(d / "{filename}.jpg.mask.png"), masking_mode=Metashape.MaskingModeFile,
                                cameras=cams)
        n = add_markers(chunk, gcp_csv, clicks)
        print(f"[build] {shot:28s} {len(chunk.cameras):4d} images  {len(chunk.markers):2d} markers  {n:4d} clicks",
              flush=True)
    doc.save()


def groupby_dir(cams):
    g = collections.defaultdict(list)
    for c in cams:
        g[Path(c.photo.path).parent].append(c)
    return g


def optimize(chunk):
    chunk.optimizeCameras(fit_f=True, fit_cx=True, fit_cy=True, fit_k1=True, fit_k2=False, fit_k3=False,
                          fit_k4=False, fit_p1=False, fit_p2=False, fit_b1=False, fit_b2=False)


def placed_markers(chunk):
    out = []
    for m in chunk.markers:
        if m.position is not None and sum(1 for c in m.projections.keys() if c.transform is not None) >= 2:
            out.append(m)
    return out


def align(psx):
    doc = Metashape.Document()
    doc.open(str(psx))
    for chunk in doc.chunks:
        base = chunk.label.split(" ")[0]
        if base == "singles":
            continue
        try:
            chunk.matchPhotos(downscale=1, generic_preselection=True, reference_preselection=False,
                              filter_mask=True, mask_tiepoints=False, filter_stationary_points=True,
                              keypoint_limit=60000, tiepoint_limit=10000, keep_keypoints=True, guided_matching=True)
            chunk.alignCameras(adaptive_fitting=False)
        except Exception as e:
            print(f"[align] {base}: {e}", flush=True)
        ok = sum(c.transform is not None for c in chunk.cameras)
        if ok < 2:
            chunk.label = base + " NOT ALIGNED"
        elif len(placed_markers(chunk)) < 3:
            chunk.label = base + " FEW MARKERS"
        else:
            chunk.updateTransform()
            optimize(chunk)
            f = Metashape.TiePoints.Filter()
            f.init(chunk, criterion=Metashape.TiePoints.Filter.ReprojectionError)
            f.removePoints(1.0)
            chunk.updateTransform()
            optimize(chunk)
            chunk.label = base + " OK"
        print(f"[align] {chunk.label}: {ok}/{len(chunk.cameras)} frames, {len(placed_markers(chunk))} markers placed",
              flush=True)
        doc.save()
    report(psx, doc)


def marker_errors(chunk):
    T = chunk.transform.matrix
    rows = []
    for m in placed_markers(chunk):
        d = chunk.crs.project(T.mulp(m.position)) - m.reference.location if T is not None else None
        px = []
        for c, pr in m.projections.items():
            if c.transform is None:
                continue
            uv = c.project(m.position)
            if uv is not None:
                px.append(float(((uv[0] - pr.coord[0]) ** 2 + (uv[1] - pr.coord[1]) ** 2) ** 0.5))
        rows.append((m.label, d, sorted(px)))
    return rows


def report(psx, doc=None):
    if doc is None:
        doc = Metashape.Document()
        doc.open(str(psx), read_only=True)
    print("chunk                                   frames  markers  3D err mm (median / max)  click px (median)")
    for chunk in doc.chunks:
        ok = sum(c.transform is not None for c in chunk.cameras)
        rows = marker_errors(chunk) if chunk.label.endswith(" OK") else []
        e3 = sorted(r[1].norm() * 1000 for r in rows if r[1] is not None)
        px = sorted(p for r in rows for p in r[2])
        if e3:
            print(f"{chunk.label:40s} {ok:3d}/{len(chunk.cameras):<3d} {len(rows):5d}   {e3[len(e3) // 2]:8.0f} / {e3[-1]:7.0f}"
                  f"          {px[len(px) // 2]:6.1f}")
            bad = [f"{r[0].split()[-1]}:{r[1].norm() * 1000:.0f}" for r in rows if r[1] is not None and r[1].norm() > 0.5]
            if bad:
                print(f"{'':44s}markers > 0.5 m: {' '.join(bad)}")
        else:
            print(f"{chunk.label:40s} {ok:3d}/{len(chunk.cameras):<3d} {len(chunk.markers):5d}")


if __name__ == "__main__":
    cmd, psx = sys.argv[1], Path(sys.argv[2]).resolve()
    if not Metashape.app.activated:
        sys.exit("Metashape Pro is not activated")
    {"build": lambda: build(psx, *sys.argv[3:]), "align": lambda: align(psx), "report": lambda: report(psx)}[cmd]()
