"""Align + mesh a set of shots in RealityScan with ground control points (local Euclidean, metres).

    python tools_rs_gcp_run.py <run-dir> <gcp-dir> <accuracy_m> <shot> [<shot> ...]

gcp-dir holds measurements.csv (image,point,x,y) and gcp.csv (point,x,y,z) from
tools_gcp_from_hull.py. The project and output coordinate systems are set to
Local:1 (Euclidean), so x/y/z are read as metres in the Rhino frame. Each control
point becomes a ground control point (type 1) with the given accuracy. Shots get one
calibration group each (lens free), as in step4_realityscan.py. Components that are
georeferenced by control points are merged (sfmMergeGeoreferencedComponents). Exports
the largest component as <run-dir>/export/piece.obj with rs_export_absolute.xml
(exportCoordinateSystemType 3 = the control points' frame; without it RealityScan
exports in its internal component frame), metres.
"""
import subprocess
import sys
from pathlib import Path

import config
from step4_realityscan import RS_EXE, THOROUGH, WORK


def main(run_dir, gcp_dir, accuracy, *shots):
    """A shot given as 'priors=<dir>' is not a shot: the XMP pose priors in <dir>
    (tools_pnp_priors.py) are put next to their images for this run and removed after."""
    priors = [Path(s.split("=", 1)[1]) for s in shots if s.startswith("priors=")]
    lock = [s.split("=", 1)[1] for s in shots if s.startswith("lock=")]
    align_only = "align_only" in shots      # stop after the alignment (no mesh / texture)
    no_groups = "nogroups" in shots         # no shared calibration group per shot (each image its own lens)
    shots = [s for s in shots if not s.startswith(("priors=", "lock=")) and s not in ("align_only", "nogroups")]
    placed = []
    for d in priors:
        for x in d.glob("*.xmp"):
            shot = next((s for s in shots if (WORK / "input" / s / f"{x.stem}.jpg").exists()), None)
            if shot:
                dst = WORK / "input" / shot / x.name
                dst.write_bytes(x.read_bytes())
                placed.append(dst)
    if "all" in lock:      # lock=all: every image that got a prior
        lock = [str(p.with_suffix(".jpg")) for p in placed]
    try:
        return run(run_dir, gcp_dir, accuracy, shots, bool(placed), lock, align_only, no_groups)
    finally:
        for p in placed:
            p.unlink(missing_ok=True)


def run(run_dir, gcp_dir, accuracy, shots, with_priors, lock=(), align_only=False, no_groups=False):
    """lock: image name prefixes, or full image paths, whose calibration (focal from
    their XMP prior) is fixed with the XMP lens (zero distortion), and whose XMP pose is
    locked. With a lock no image gets a shared calibration group (each frame keeps its
    own zoom). No -writeProgress: runs with it crashed alignment (MSS_STR001) where the
    same command without it did not."""
    run_dir, gcp_dir = Path(run_dir).absolute(), Path(gcp_dir).absolute()
    (run_dir / "export").mkdir(parents=True, exist_ok=True)
    project = run_dir / f"{config.SHIP_NAME}.rsproj"
    cmd = [str(RS_EXE), "-headless", "-silent", str(run_dir / "crash"), "-stdConsole",
           "-set", "appQuitOnError=true",
           "-newScene", "-setProjectCoordinateSystem", "Local:1", "-setOutputCoordinateSystem", "Local:1"]
    extra = ["sfmMergeGeoreferencedComponents=true"] + (["sfmEnableCameraPrior=true"] if with_priors else [])
    for s in THOROUGH + extra:
        cmd += ["-set", s]
    for shot in shots:
        cmd += ["-addFolder", str((WORK / "input" / shot).absolute())]
    for group, shot in enumerate(shots):
        if lock or no_groups:      # a calibration group next to locked cameras crashes RS 2.2 (MSS_STR001)
            break
        cmd += ["-selectImage", f"g/{shot}/", "set", "-setPriorCalibrationGroup", str(group),
                "-setPriorLensGroup", str(group)]
    use_gcp = gcp_dir.name != "none"      # gcp-dir "none": no control points (camera priors only)
    if use_gcp:
        cmd += ["-importControlPointsMeasurements", str(gcp_dir / "measurements.csv")]
    # one command line can't hold 8 commands per control point (Windows length limit):
    # the lock and control point edits go into an .rscmd file, one command per line
    lines = ["-deselectAllImages"]
    for item in lock:
        lines.append(f'-selectImage "{item}" union' if ("\\" in item or "/" in item and not item.startswith("g/"))
                     else f"-selectImage g/{item}/ union")
    if lock:
        for kv in ("inpPose=3", "inpCalibration=2", "inpDistortion=2"):   # locked; pose 2 or a fixed lens alone crash RS 2.2 (MSS_STR001)
            lines.append(f"-editInputSelection {kv}")
        lines.append("-deselectAllImages")
    for line in (gcp_dir / "gcp.csv").read_text(encoding="utf-8").splitlines() if use_gcp else []:
        name, x, y, z = line.split(",")
        lines.append(f"-selectControlPoint {name}")
        for kv in ("gpType=1", f"gpP1={x}", f"gpP2={y}", f"gpP3={z}",
                   f"gpuP1={accuracy}", f"gpuP2={accuracy}", f"gpuP3={accuracy}"):
            lines.append(f'-editControlPointSelection "{kv}"')
    rscmd = run_dir / "control_points.rscmd"
    rscmd.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cmd += ["-execRSCMD", str(rscmd)]
    cmd += ["-align", "-selectMaximalComponent", "-save", str(project),
            ] + (["-exportControlPointsMeasurements", str(run_dir / "export" / "cp_after.csv")] if use_gcp else [])
    if not align_only:
        cmd += ["-setReconstructionRegionAuto", "-calculateNormalModel",
                "-selectLargeTrianglesRel", "10", "-removeSelectedTriangles", "-cleanModel",
                "-unwrap", "-calculateTexture", "-save", str(project),
                "-exportSelectedModel", str(run_dir / "export" / "piece.obj"),
                str(Path(__file__).parent.absolute() / "rs_export_absolute.xml")]
    cmd += ["-quit"]
    (run_dir / "command.txt").write_text(subprocess.list2cmdline(cmd), encoding="utf-8")
    with open(run_dir / "rs_console.log", "w", encoding="utf-8", errors="replace") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    print("exit", r.returncode, "| exported:", sorted(p.name for p in (run_dir / "export").iterdir()))
    return r.returncode


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
