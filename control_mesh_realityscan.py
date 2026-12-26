"""Use the RealityScan CLI as the mesher for a prepared control-point alignment."""
import json
from pathlib import Path
import shutil
import subprocess
from xml.etree import ElementTree

import config
from step4_hybrid import image_cameras


def stage_realityscan(work):
    dense = work / "dense"
    sparse = dense / "sparse"
    images = image_cameras(sparse)
    target = work / "realityscan"
    target.mkdir(exist_ok=True)
    inputs = target / "input"
    inputs.mkdir(exist_ok=True)
    for name in images:
        photo = dense / "images" / name
        mask = work / "fusion-masks" / name.parent / (name.name + ".png")
        if not photo.is_file() or not mask.is_file():
            raise FileNotFoundError(f"Missing rectified photo or mask: {name}")
        destination = inputs / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            try:
                destination.hardlink_to(photo)
            except OSError:
                shutil.copyfile(photo, destination)
        shutil.copyfile(mask, destination.with_name(destination.name + ".mask.png"))
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        shutil.copyfile(sparse / name, inputs / name)
    params = ElementTree.parse(config.ROOT / "rs_export_absolute.xml")
    params.getroot().set("exportModelByParts", "0")
    params.getroot().set("exportMaterials", "1")
    params.write(target / "export.xml", encoding="utf-8")
    print(f"Staged {len(images)} cameras and masks at {inputs}", flush=True)
    return target


def surface_cloud(mesh, cloud):
    """Export mesh vertices as a surface sample cloud."""
    with mesh.open("rb") as file:
        vertices = sum(line.startswith(b"v ") for line in file)
    if not vertices:
        raise ValueError(f"No vertices in {mesh}")
    with mesh.open("rb") as source, cloud.open("wb") as target:
        target.write(f"ply\nformat ascii 1.0\nelement vertex {vertices}\n"
                     "property float x\nproperty float y\nproperty float z\nend_header\n".encode())
        for line in source:
            if line.startswith(b"v "):
                target.write(b" ".join(line.split()[1:4]) + b"\n")


def realityscan(work, executable, quality, stage_only):
    target = stage_realityscan(work)
    export = target / "export"
    export.mkdir(exist_ok=True)
    model = export / "turva-rs.obj"
    project = target / "turva-rs.rsproj"
    if model.exists() and not stage_only:
        raise FileExistsError(f"RealityScan export already exists: {model}")
    if not executable.is_file():
        raise FileNotFoundError(f"RealityScan executable not found: {executable}")
    commands = {"preview": "-calculatePreviewModel", "normal": "-calculateNormalModel",
                "high": "-calculateHighModel"}
    # -loadColmap does not pick up <image>.mask.png layers (checked: the saved project had none, and
    # masked sky was meshed). Attach every mask explicitly, by image index in images.txt order.
    lines = [l for l in (target / "input/images.txt").read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    names = [l.split(maxsplit=9)[9] for l in lines[0::2] if len(l.split()) >= 10]
    masks = target / "masks.rscmd"
    masks.write_text("".join(f'-setImageLayer {i} "{target / "input" / (n + ".mask.png")}" mask\n'
                             for i, n in enumerate(names) if (target / "input" / (n + ".mask.png")).is_file()),
                     encoding="utf-8")
    command = [str(executable), "-headless", "-silent", str(target / "crash"), "-stdConsole",
               "-writeProgress", str(target / "progress.txt"), "10", "-set", "appQuitOnError=true",
               "-loadColmap", str(target / "input/images.txt"), "-execRSCMD", str(masks),
               "-selectMaximalComponent", "-setReconstructionRegionAuto", "-save", str(project),
               commands[quality], "-save", str(project), "-unwrap", "-calculateTexture",
               "-save", str(project), "-exportSelectedModel", str(model), str(target / "export.xml"), "-quit"]
    (target / "command.txt").write_text(subprocess.list2cmdline(command), encoding="utf-8")
    if stage_only:
        return
    with (target / "rs_console.log").open("w", encoding="utf-8") as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if process.returncode or not model.is_file():
        raise RuntimeError(f"RealityScan exit code {process.returncode}; see {target / 'rs_console.log'}")
    cloud = export / "turva-rs-surface.ply"
    surface_cloud(model, cloud)
    report = {"backend": "RealityScan", "quality": quality,
              "point_cloud": "vertices sampled from the mesh",
              "coordinate_reference": "imported Rhino-based camera estimate; verify against independent points"}
    (export / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"RealityScan mesh: {model}\nSurface point cloud: {cloud}", flush=True)
