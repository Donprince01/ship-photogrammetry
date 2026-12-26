"""Metashape Pro project from the t9b image set, with the user's clicks as markers and the Rhino
positions as marker reference coordinates (local metres, Rhino frame: X = bow, Z up).

    python tools_ms_gcp.py build  <out.psx> <rs-project.rsproj> <cp_measurements.csv> <gcp.csv>
    python tools_ms_gcp.py align  <out.psx>
    python tools_ms_gcp.py refs   <out.psx> <gcp.csv>   (new marker positions, optimise again)
    python tools_ms_gcp.py report <out.psx>

build : one sensor per shot folder/video (lens f, cx, cy, k1 free); RealityScan masks (<image>.mask.png)
        when present; every click becomes a marker projection; gcp.csv = point,x,y,z,accuracy (metres).
align : match + align (second pass for loose cameras), optimise with the markers, filter tie points,
        optimise again, save, report.
report: marker errors (3D vs reference, reprojection px), aligned cameras per shot, worst clicks.
The RealityScan projects and the user's files are not touched.
"""
import collections
import re
import sys
from pathlib import Path

import Metashape

LOCAL = ('LOCAL_CS["Local Coordinates (m)",LOCAL_DATUM["Local Datum",0],'
         'UNIT["metre",1,AUTHORITY["EPSG","9001"]]]')


def shot_of(p):
    stem = p.stem
    m = re.match(r"(.+)_\d{4}$", stem)
    return f"{p.parent.name}/{m.group(1) if m else stem}"


def build(psx, rsproj, cp_csv, gcp_csv):
    rsproj = Path(rsproj)
    t = rsproj.read_text(encoding="utf-8")
    files = []
    for f in re.findall(r'<input [^>]*?fileName="([^"]*)"', t):
        if f.lower().endswith(".jpg"):
            p = (rsproj.parent / f.replace("\\", "/")).resolve()
            if p.exists() and p not in files:
                files.append(p)
    # never use images the user set aside: any file whose name is in by_angle/_doubles, by_angle/unplaced
    # or a "DO NOT USE" folder anywhere under work-rs-data2 (matched by file name, wherever the copy lives)
    W = Path(__file__).parent / "work-rs-data2"
    skip_dirs = [W / "by_angle" / "_doubles", W / "by_angle" / "unplaced"] + \
                [d for d in W.rglob("*") if d.is_dir() and d.name.lower().replace("_", " ") == "do not use"]
    skip = {p.name.lower() for d in skip_dirs if d.exists() for p in d.rglob("*.jpg")}
    n0 = len(files)
    files = [p for p in files if p.name.lower() not in skip and not any(d in p.parents for d in skip_dirs)]
    print(f"[build] {len(files)} images ({n0 - len(files)} left out: doubles / unplaced / DO NOT USE)", flush=True)
    doc = Metashape.Document()
    doc.save(str(psx))
    chunk = doc.addChunk()
    chunk.crs = Metashape.CoordinateSystem(LOCAL)
    chunk.marker_crs = Metashape.CoordinateSystem(LOCAL)
    groups = collections.defaultdict(list)
    for p in files:
        groups[shot_of(p)].append(p)
    by_path = {}
    for shot, paths in sorted(groups.items()):
        before = {c.key for c in chunk.cameras}
        chunk.addPhotos([str(p) for p in paths], load_reference=False)
        cams = [c for c in chunk.cameras if c.key not in before]
        if not cams:
            continue
        sensor = chunk.addSensor(cams[0].sensor)
        sensor.label = shot
        sensor.fixed_params = ["K2", "K3", "K4", "P1", "P2", "B1", "B2"]
        for c in cams:
            c.sensor = sensor
            c.reference.enabled = False
            by_path[Path(c.photo.path).resolve().as_posix().lower()] = c
        masked = [c for c in cams if Path(c.photo.path + ".mask.png").exists()]
        if masked:
            d = Path(masked[0].photo.path).parent
            chunk.generateMasks(path=str(d / "{filename}.jpg.mask.png"), masking_mode=Metashape.MaskingModeFile,
                                cameras=masked)
    for s in list(chunk.sensors):
        if not any(c.sensor == s for c in chunk.cameras):
            chunk.remove([s])
    print(f"[build] {len(chunk.cameras)} cameras, {len(chunk.sensors)} sensors", flush=True)
    markers, n, miss = {}, 0, 0
    for l in Path(gcp_csv).read_text(encoding="utf-8").splitlines():
        name, x, y, z, acc = [v.strip() for v in l.split(",")]
        m = chunk.addMarker()
        m.label = name
        m.reference.location = Metashape.Vector([float(x), float(y), float(z)])
        m.reference.accuracy = Metashape.Vector([float(acc)] * 3)
        m.reference.enabled = True
        markers[name] = m
    for l in Path(cp_csv).read_text(encoding="utf-8").splitlines():
        q = [v.strip() for v in l.split(",")]
        if len(q) < 4:
            continue
        c = by_path.get(Path(q[0]).resolve().as_posix().lower())
        if c is None or q[1] not in markers:
            miss += 1
            continue
        markers[q[1]].projections[c] = Metashape.Marker.Projection(Metashape.Vector([float(q[2]), float(q[3])]), True)
        n += 1
    print(f"[build] {len(markers)} markers, {n} clicks ({miss} skipped: image or point not in project)", flush=True)
    doc.save()


def optimize(chunk):
    chunk.updateTransform()          # fit the model to the marker reference positions first
    chunk.optimizeCameras(fit_f=True, fit_cx=True, fit_cy=True, fit_k1=True, fit_k2=False, fit_k3=False,
                          fit_k4=False, fit_p1=False, fit_p2=False, fit_b1=False, fit_b2=False)


def align(psx):
    doc = Metashape.Document()
    doc.open(str(psx))
    chunk = doc.chunk
    chunk.matchPhotos(downscale=1, generic_preselection=True, reference_preselection=False, filter_mask=True,
                      mask_tiepoints=False, filter_stationary_points=True, keypoint_limit=60000,
                      tiepoint_limit=10000, keep_keypoints=True, guided_matching=True)
    doc.save()
    chunk.alignCameras(adaptive_fitting=False)
    loose = [c for c in chunk.cameras if c.transform is None]
    if loose:
        try:
            chunk.alignCameras(cameras=loose, reset_alignment=False, adaptive_fitting=False)
        except Exception as e:
            print(f"[align] second pass for {len(loose)} cameras: {e}", flush=True)
    doc.save()
    optimize(chunk)
    f = Metashape.TiePoints.Filter()
    f.init(chunk, criterion=Metashape.TiePoints.Filter.ReprojectionError)
    f.removePoints(1.0)
    optimize(chunk)
    doc.save()
    report(psx, doc)


def refs(psx, gcp_csv):
    """Replace the marker reference positions with gcp.csv and optimise again (no new alignment)."""
    doc = Metashape.Document()
    doc.open(str(psx))
    chunk = doc.chunk
    by = {m.label: m for m in chunk.markers}
    for l in Path(gcp_csv).read_text(encoding="utf-8").splitlines():
        name, x, y, z, acc = [v.strip() for v in l.split(",")]
        m = by.get(name) or chunk.addMarker()
        m.label = name
        m.reference.location = Metashape.Vector([float(x), float(y), float(z)])
        m.reference.accuracy = Metashape.Vector([float(acc)] * 3)
        m.reference.enabled = True
    optimize(chunk)
    doc.save()
    report(psx, doc)


def report(psx, doc=None):
    if doc is None:
        doc = Metashape.Document()
        doc.open(str(psx), read_only=True)
    chunk = doc.chunk
    per = collections.Counter(c.sensor.label for c in chunk.cameras)
    ok = collections.Counter(c.sensor.label for c in chunk.cameras if c.transform is not None)
    print(f"[report] {sum(ok.values())}/{len(chunk.cameras)} cameras aligned")
    for s in sorted(per):
        print(f"   {s:45s} {ok[s]:4d}/{per[s]}")
    T = chunk.transform.matrix
    if T is None:
        print("[report] chunk is not referenced (too few markers in aligned cameras)")
        return
    rows, worst = [], []
    for m in chunk.markers:
        if m.position is None:
            rows.append((m.label, None, 0, 0))
            continue
        est = chunk.crs.project(T.mulp(m.position))
        d = est - m.reference.location
        errs = []
        for c, pr in m.projections.items():
            if c.transform is None:
                continue
            uv = c.project(m.position)
            if uv is None:
                continue
            e = float(((uv[0] - pr.coord[0]) ** 2 + (uv[1] - pr.coord[1]) ** 2) ** 0.5)
            errs.append(e)
            worst.append((e, m.label, Path(c.photo.path).name))
        errs.sort()
        rows.append((m.label, d, len(errs), errs[len(errs) // 2] if errs else 0))
    print("marker      3D error mm (dX dY dZ)          clicks  median px")
    for lab, d, n, med in sorted(rows, key=lambda r: int(r[0].split()[-1])):
        if d is None:
            print(f"{lab:10s}  not placed")
        else:
            print(f"{lab:10s} {d.norm() * 1000:7.0f} ({d.x * 1000:6.0f} {d.y * 1000:6.0f} {d.z * 1000:6.0f})  {n:5d} {med:8.1f}")
    print("worst clicks (px):")
    for e, lab, img in sorted(worst, reverse=True)[:25]:
        print(f"   {e:8.1f}  {lab:10s} {img}")


if __name__ == "__main__":
    cmd, psx = sys.argv[1], Path(sys.argv[2]).resolve()
    if not Metashape.app.activated:
        sys.exit("Metashape Pro is not activated")
    if cmd == "build":
        build(psx, *sys.argv[3:])
    elif cmd == "refs":
        refs(psx, sys.argv[3])
    elif cmd == "align":
        align(psx)
    else:
        report(psx)
