"""RealityScan full run: RS aligns the photos itself, tied by the user's control-point clicks.

    python tools_rs_full_gcp.py <run-dir> <ba-dir> <clicks.csv> <accuracy_m> [priors] [nogcp] [align_only]

Photos: the cameras of <ba-dir> (an anchored BA), taken from their original files in by_angle
(or the --swap file recorded in <ba-dir>/../<v-dir> is ignored: originals only). Masks
(<photo>.mask.png next to the photo) are attached explicitly as mask layers.
Ground control: <ba-dir>/ba-points.csv positions (metres, Local:1 Euclidean), accuracy <accuracy_m>.
Measurements: the clicks of those photos (point N -> pN).
priors: the <ba-dir> camera poses are written as XMP pose priors (sfmEnableCameraPrior).
nogcp: no control points at all (only with priors).
Video frames of one shot share one calibration group; every still has its own.
"""
import csv
import ntpath
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

import config
import tools_ba_cams as B
from step4_realityscan import RS_EXE, THOROUGH

BY_ANGLE = config.ROOT / "work-rs-data2/by_angle"
SKIP = ("do not use", "_doubles", "unplaced")


def originals():
    out = {}
    for p in BY_ANGLE.rglob("*"):
        if p.suffix.casefold() in (".jpg", ".jpeg", ".png") and ".mask." not in p.name.casefold() \
                and not any(s in str(p).casefold() for s in SKIP):
            out.setdefault(p.name.casefold(), p)
    return out


def xmp(path, R, t, f, w, h):
    """RealityScan XMP pose prior (world->camera R, t; position = camera centre)."""
    C = -R.T @ t
    rot = " ".join(f"{v:.9f}" for v in R.ravel())
    focal35 = f / max(w, h) * 36.0
    path.write_text(f'''<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description xcr:Version="3" xcr:PosePrior="initial" xcr:Coordinates="absolute"
       xcr:DistortionModel="brown3" xcr:FocalLength35mm="{focal35:.6f}"
       xcr:Skew="0" xcr:AspectRatio="1" xcr:PrincipalPointU="0" xcr:PrincipalPointV="0"
       xcr:CalibrationPrior="initial" xcr:CalibrationGroup="-1" xcr:DistortionGroup="-1"
       xcr:InTexturing="1" xcr:InMeshing="1" xmlns:xcr="http://www.capturingreality.com/ns/xcr/1.1#">
      <xcr:Rotation>{rot}</xcr:Rotation>
      <xcr:Position>{C[0]:.6f} {C[1]:.6f} {C[2]:.6f}</xcr:Position>
      <xcr:DistortionCoeficients>0 0 0 0 0 0</xcr:DistortionCoeficients>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
''', encoding="utf-8")


def main(run_dir, ba_dir, clicks_csv, accuracy, *flags):
    run_dir, ba_dir = Path(run_dir).absolute(), Path(ba_dir).absolute()
    priors, use_gcp, align_only = "priors" in flags, "nogcp" not in flags, "align_only" in flags
    run_dir.mkdir(parents=True, exist_ok=True); (run_dir / "export").mkdir(exist_ok=True)
    X, poses = B.load(ba_dir)
    files = originals()
    imgdir = run_dir / "images"; imgdir.mkdir(exist_ok=True)
    names = []
    for key in sorted(poses):
        src = files.get(key)
        if src is None:
            continue
        dst = imgdir / src.name
        if not dst.exists():
            try:
                dst.hardlink_to(src)
            except OSError:
                dst.write_bytes(src.read_bytes())
        mask = src.with_name(src.name + ".mask.png")
        if mask.is_file():
            (imgdir / mask.name).write_bytes(mask.read_bytes())
        if priors:
            R, t, c = poses[key]
            xmp(dst.with_suffix(".xmp"), np.asarray(R), np.asarray(t), c[2], c[0], c[1])
        names.append(dst)
    keys = {p.name.casefold() for p in names}
    # control points
    pts = {r["point"]: (float(r["x"]), float(r["y"]), float(r["z"])) for r in csv.DictReader(open(ba_dir / "ba-points.csv", encoding="utf-8"))}
    meas = [(ntpath.basename(r[0]), r[1].strip(), r[2], r[3]) for r in csv.reader(open(clicks_csv, encoding="utf-8-sig"))
            if len(r) >= 4 and ntpath.basename(r[0]).casefold() in keys and r[1].strip() in pts]
    import cv2
    size = {}
    def inside(n, u, v):
        k = n.casefold()
        if k not in size:
            p = next(q for q in names if q.name.casefold() == k)
            im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
            size[k] = (im.shape[1] * 2, im.shape[0] * 2)
        w, h = size[k]
        return 0 <= float(u) < w and 0 <= float(v) < h
    n0 = len(meas); meas = [m for m in meas if inside(m[0], m[2], m[3])]
    print(f"left out {n0 - len(meas)} clicks outside their photo", flush=True)
    pn = lambda l: "p" + l.split()[-1]
    by_name = {p.name.casefold(): p.name for p in names}
    (run_dir / "measurements.csv").write_text("".join(f"{by_name[n.casefold()]},{pn(l)},{u},{v}\n" for n, l, u, v in meas), encoding="utf-8")
    used = sorted({l for _, l, _, _ in meas}, key=lambda l: int(l.split()[-1]))
    # command
    project = run_dir / "turva_rs_full.rsproj"
    lines = []
    for p in names:
        lines.append(f'-add "{p}"')
    groups = {}
    for i, p in enumerate(names):
        m = re.match(r"(.+)_s\d{3}_\d+$", p.stem)
        if m and "nogroups" not in flags:      # shared lens groups crashed RS 2.2 alignment (MSS_STR001)
            groups.setdefault(m.group(1), []).append(p)
    for g, (shot, ims) in enumerate(sorted(groups.items())):
        lines.append("-deselectAllImages")
        for p in ims:
            lines.append(f'-selectImage "{p}" union')
        lines += [f"-setPriorCalibrationGroup {g}", f"-setPriorLensGroup {g}"]
    lines.append("-deselectAllImages")
    for i, p in enumerate(names):
        mask = imgdir / (p.name + ".mask.png")
        if mask.is_file():
            lines.append(f'-setImageLayer {i} "{mask}" mask')
    if use_gcp:
        lines.append(f'-importControlPointsMeasurements "{run_dir / "measurements.csv"}"')
        for l in used:
            x, y, z = pts[l]
            lines.append(f"-selectControlPoint {pn(l)}")
            for kv in ("gpType=1", f"gpP1={x}", f"gpP2={y}", f"gpP3={z}",
                       f"gpuP1={accuracy}", f"gpuP2={accuracy}", f"gpuP3={accuracy}"):
                lines.append(f'-editControlPointSelection "{kv}"')
    rscmd = run_dir / "setup.rscmd"; rscmd.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sets = THOROUGH + ["sfmMergeGeoreferencedComponents=true"] + (["sfmEnableCameraPrior=true"] if priors else [])
    cmd = [str(RS_EXE), "-headless", "-silent", str(run_dir / "crash"), "-stdConsole", "-set", "appQuitOnError=true",
           "-newScene", "-setProjectCoordinateSystem", "Local:1", "-setOutputCoordinateSystem", "Local:1"]
    for s in sets:
        cmd += ["-set", s]
    cmd += ["-execRSCMD", str(rscmd), "-save", str(project), "-align", "-selectMaximalComponent", "-save", str(project),
            "-exportRegistration", str(run_dir / "export" / "registration.csv"), str(config.ROOT / "rs_export_registration.xml")] \
        if (config.ROOT / "rs_export_registration.xml").is_file() else \
        ["-execRSCMD", str(rscmd), "-save", str(project), "-align", "-selectMaximalComponent", "-save", str(project)]
    if use_gcp:
        cmd += ["-exportControlPointsMeasurements", str(run_dir / "export" / "cp_after.csv")]
    if not align_only:
        cmd += ["-setReconstructionRegionAuto", "-calculateHighModel", "-save", str(project),
                "-unwrap", "-calculateTexture", "-save", str(project),
                "-exportSelectedModel", str(run_dir / "export" / "turva_rs_full.obj"), str(config.ROOT / "rs_export_absolute.xml")]
    cmd += ["-quit"]
    (run_dir / "command.txt").write_text(subprocess.list2cmdline(cmd), encoding="utf-8")
    print(f"{len(names)} photos, {len(meas)} measurements on {len(used)} points, {len(groups)} video groups, "
          f"priors={priors} gcp={use_gcp}", flush=True)
    with open(run_dir / "rs_console.log", "w", encoding="utf-8", errors="replace") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    print("exit", r.returncode, "| exported:", sorted(p.name for p in (run_dir / "export").iterdir()), flush=True)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
