"""Alternative step 4: align, mesh and texture in RealityScan (headless), from the same frames and masks.

  python step4_realityscan.py prepare   copy the selected frames + masks into work-rs/input (RealityScan naming)
  python step4_realityscan.py run       run RealityScan headless and export work-rs/export/<ship>_rs.obj

Input selection is identical to the COLMAP route (manifest, REJECT_SHOTS, FRAME_RANGES).
Each shot gets its own prior calibration group (one lens/zoom per shot), masks are
'<frame>.jpg.mask.png' layers (white = ship). The exported OBJ is in RealityScan's own
arbitrary scale; scale/orient it afterwards (see README).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import config

RS_EXE = Path(r"C:\Program Files\Epic Games\RealityScan_2.2\RealityScan.exe")
# one RealityScan work folder per data set (work-rs = first set "data", work-rs-data2, ...)
WORK = config.ROOT / ("work-rs" if config.DATA_DIR.name == "data" else f"work-rs-{config.DATA_DIR.name}")


def selected():
    manifest = json.loads(config.MANIFEST.read_text(encoding="utf-8"))
    for shot, frames in manifest.items():
        if shot in config.REJECT_SHOTS:
            continue
        keep = [f for f in frames if getattr(config, "keep_frame", lambda s, f: True)(shot, f)]
        # video shots need >= 2 frames; a reference photo is a one-image "shot"
        if len(keep) >= 2 or (shot.startswith("photo_") and keep):
            yield shot, keep


def prepare():
    from PIL import Image

    src_root = WORK / "input"
    if src_root.exists():
        sys.exit(f"{src_root} exists; delete it to prepare again")
    n = 0
    for shot, frames in selected():
        d = src_root / shot
        d.mkdir(parents=True)
        for f in frames:
            shutil.copy2(config.FRAME_DIR / shot / f, d / f)
            mask = config.MASK_DIR / shot / f"{Path(f).stem}_mask.png"
            Image.open(mask).convert("L").point(lambda v: 255 if v >= 128 else 0).save(d / f"{f}.mask.png")
            n += 1
    print(f"{n} frames with masks in {src_root}")


THOROUGH = [  # more matching effort: links different videos better
    "sfmImagesOverlap=Low", "sfmDetectorSensitivity=High", "sfmPreselectorFeatures=20000",
    "sfmMaxFeaturesPerImage=80000", "sfmForceComponentRematch=true",
]


def run(run_dir=None, settings=(), align_passes=1, only=None):
    """only: optional list of shot folder names to use (subset test); default all of work-rs/input."""
    src_root = WORK / "input"
    run_dir = Path(run_dir) if run_dir else WORK
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "export"
    out.mkdir(parents=True, exist_ok=True)
    project = run_dir / f"{config.SHIP_NAME}.rsproj"
    obj = out / f"{config.SHIP_NAME}_rs.obj"
    shots = sorted(p for p in src_root.iterdir() if p.is_dir() and (not only or p.name in only))

    cmd = [str(RS_EXE), "-headless", "-silent", str(run_dir / "crash"), "-stdConsole",
           "-writeProgress", str(run_dir / "progress.txt"), "10",
           "-set", "appQuitOnError=true", "-newScene"]
    for s in settings:
        cmd += ["-set", s]
    for group, shot in enumerate(shots):
        cmd += ["-addFolder", str(shot)]
    for group, shot in enumerate(shots):
        cmd += ["-selectImage", f"g/{shot.name}/", "set",
                "-setPriorCalibrationGroup", str(group), "-setPriorLensGroup", str(group)]
    cmd += ["-deselectAllImages"] + ["-align"] * align_passes
    cmd += ["-selectMaximalComponent",
            "-exportSparsePointCloud", str(out / f"{config.SHIP_NAME}_rs_sparse.ply"),
            "-save", str(project),
            "-setReconstructionRegionAuto",
            "-calculateNormalModel",
            "-selectLargeTrianglesRel", "10", "-removeSelectedTriangles",
            "-cleanModel",
            "-unwrap", "-calculateTexture",
            "-save", str(project),
            "-exportSelectedModel", str(obj),
            "-quit"]
    (run_dir / "command.txt").write_text(subprocess.list2cmdline(cmd), encoding="utf-8")
    print(subprocess.list2cmdline(cmd)[:400], "...")
    with open(run_dir / "rs_console.log", "w", encoding="utf-8", errors="replace") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    print("RealityScan exit code", r.returncode, "| exported:", obj.exists())
    return r.returncode


def _rs(cmd, run_dir, tag):
    """Run one headless RealityScan session; return (exit code, last 'Finalizing N components')."""
    base = [str(RS_EXE), "-headless", "-silent", str(run_dir / "crash"), "-stdConsole",
            "-writeProgress", str(run_dir / "progress.txt"), "10", "-set", "appQuitOnError=true"]
    log_path = run_dir / f"rs_{tag}.log"
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        r = subprocess.run(base + cmd, stdout=log, stderr=subprocess.STDOUT)
    import re
    comps = re.findall(r"Finalizing (\d+) components", log_path.read_text(encoding="utf-8", errors="replace"))
    return r.returncode, int(comps[-1]) if comps else None


def iterate(src_project, run_dir, max_rounds=5, settings=THOROUGH):
    """Re-align an existing project until the component count stops dropping, then mesh.

    Each round: load, -align (component rematch on), save. RealityScan keeps the
    registration between rounds, so every pass can attach more of the separate
    components to the main one. Image paths in the project are relative
    (..\\input\\...), so run_dir must sit next to the original run (work-rs/<name>).
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    project = run_dir / f"{config.SHIP_NAME}.rsproj"
    sets = [x for s in settings for x in ("-set", s)]
    current, history = Path(src_project), []
    for i in range(1, max_rounds + 1):
        code, comps = _rs(sets + ["-load", str(current), "-align", "-save", str(project), "-quit"],
                          run_dir, f"align{i}")
        history.append(comps)
        print(f"round {i}: exit {code}, {comps} components", flush=True)
        current = project
        if code != 0 or comps is None or (len(history) > 1 and comps >= history[-2]):
            break
    out = run_dir / "export"
    out.mkdir(exist_ok=True)
    obj = out / f"{config.SHIP_NAME}_rs.obj"
    code, _ = _rs(["-load", str(project), "-selectMaximalComponent",
                   "-exportSparsePointCloud", str(out / f"{config.SHIP_NAME}_rs_sparse.ply"),
                   "-setReconstructionRegionAuto", "-calculateNormalModel",
                   "-selectLargeTrianglesRel", "10", "-removeSelectedTriangles", "-cleanModel",
                   "-unwrap", "-calculateTexture", "-save", str(project),
                   "-exportSelectedModel", str(obj), "-quit"], run_dir, "mesh")
    print(f"mesh: exit {code}, exported {obj.exists()}; components per round {history}", flush=True)
    return code


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "prepare":
        prepare()
    elif stage == "run":
        sys.exit(run())
    elif stage == "run-thorough":   # second variant: more matching effort, two alignment passes
        sys.exit(run(WORK / "thorough", THOROUGH, align_passes=2))
    elif stage == "iterate":   # iterate <source-run> <new-run>: re-align until components stop dropping
        sys.exit(iterate(WORK / sys.argv[2] / f"{config.SHIP_NAME}.rsproj", WORK / sys.argv[3]))
    else:
        sys.exit(__doc__)
