"""Build a textured model from Metashape poses, COLMAP depth, and OpenMVS meshing."""
import argparse
from collections import Counter
import math
import json
import re
from pathlib import Path
import shutil

import config
from step4_colmap import executable, export_alignment, inputs, read_model, run, transform_obj


def image_cameras(model):
    names = {}
    pose_row = True
    with (model / "images.txt").open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            if pose_row and line.strip():
                fields = line.split(maxsplit=9)
                name = Path(fields[9].strip().replace("\\", "/"))
                if not all(math.isfinite(float(value)) for value in fields[1:8]):
                    raise ValueError(f"Invalid exported camera pose: {name}")
                if name.is_absolute() or ".." in name.parts:
                    raise ValueError(f"Unsupported camera image path: {name}")
                if name in names:
                    raise ValueError(f"Duplicate exported camera image: {name}")
                names[name] = int(fields[8])
            pose_row = not pose_row
    if not names:
        raise ValueError("Camera export is empty or contains duplicate image names")
    return names


def locate_export(source):
    models = [file.parent for file in source.rglob("cameras.txt")
              if (file.parent / "images.txt").is_file() and
              (file.parent / "points3D.txt").is_file()]
    if len(models) != 1:
        raise ValueError(f"Expected one COLMAP text model under {source}, found {len(models)}")
    return models[0]


def stage_views(source, model, work, names):
    from PIL import Image

    image_files = {}
    for file in source.rglob("*.png"):
        image_files.setdefault(file.name, []).append(file)
    for name in names:
        image = next((p for p in (source / "images" / name, model / name, source / name)
                      if p.is_file()), None)
        if image is None:
            candidates = [p for p in image_files.get(name.name, []) if "masks" not in p.parts]
            if len(candidates) != 1:
                raise FileNotFoundError(f"Could not locate unique exported PNG for {name}")
            image = candidates[0]

        mask_root = source / "masks" / name.parent
        exact = [p for p in (mask_root / (name.name + ".png"), mask_root / name.name)
                 if p.is_file()]
        if exact:
            mask = exact[0]
        else:
            mask_names = {name.name + ".png", name.stem + "_mask.png", name.stem + ".mask.png"}
            candidates = {p for n in mask_names for p in image_files.get(n, [])}
            candidates.update(p for p in image_files.get(name.name, []) if "masks" in p.parts)
            candidates.discard(image)
            if len(candidates) != 1:
                raise FileNotFoundError(f"Could not locate unique exported mask for {name}: {candidates}")
            mask = candidates.pop()

        image_out = work / "images" / name
        image_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, image_out)
        mask_out = work / "masks" / name.parent / (name.name + ".png")
        mask_out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(image) as photo, Image.open(mask) as mask_image:
            if photo.size != mask_image.size:
                raise ValueError(f"The exported image and mask differ in size: {name}")
            mask_image.convert("L").point(lambda value: 255 if value >= 128 else 0).save(mask_out)


def camera_parameters(model):
    cameras = {}
    for line in (model / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        ident, kind, width, height, *parameters = line.split()
        params = [float(value) for value in parameters]
        if not all(map(math.isfinite, params)):
            raise ValueError(f"Invalid camera intrinsics in {model}: {ident}")
        if kind in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
            focal, cx, cy, *distortion = params
            fx = fy = focal
        elif kind in {"PINHOLE", "OPENCV", "FULL_OPENCV"}:
            fx, fy, cx, cy, *distortion = params
        else:
            raise ValueError(f"Unsupported camera model for mask reprojection: {kind}")
        if min(fx, fy) <= 0:
            raise ValueError(f"Invalid focal length in {model}: {ident}")
        cameras[int(ident)] = (int(width), int(height), fx, fy, cx, cy, distortion)
    return cameras


def rectify_mask(mask, source, target):
    """Apply the exported COLMAP camera models using pixel centers at x+0.5."""
    import numpy as np

    sw, sh, sfx, sfy, scx, scy, coefficients = source
    tw, th, tfx, tfy, tcx, tcy, distortion = target
    # A camera whose distortion is exactly zero may stay SIMPLE_RADIAL (k=0) after
    # undistortion; that is a pinhole camera in practice.
    if mask.shape != (sh, sw) or any(distortion):
        raise ValueError("Expected an original-size mask and a pinhole output camera")
    k1, k2, p1, p2, k3, k4, k5, k6 = coefficients + [0.0] * (8 - len(coefficients))
    result = np.zeros((th, tw), dtype=np.uint8)
    x = (np.arange(tw, dtype=float) + 0.5 - tcx) / tfx
    for start in range(0, th, 128):
        stop = min(th, start + 128)
        y = (np.arange(start, stop, dtype=float)[:, None] + 0.5 - tcy) / tfy
        radius = x*x + y*y
        radial = (1 + radius*(k1 + radius*(k2 + radius*k3))) / (
            1 + radius*(k4 + radius*(k5 + radius*k6)))
        ix = np.floor(sfx*(x*radial + 2*p1*x*y + p2*(radius + 2*x*x)) + scx).astype(int)
        iy = np.floor(sfy*(y*radial + p1*(radius + 2*y*y) + 2*p2*x*y) + scy).astype(int)
        inside = (ix >= 0) & (ix < sw) & (iy >= 0) & (iy < sh)
        result[start:stop][inside] = mask[iy[inside], ix[inside]]
    return result


def add_rectified_masks(work, dense, source_model, colmap):
    import numpy as np
    from PIL import Image

    text = work / "undistorted-model"
    text.mkdir()
    run(colmap, "model_converter", "--input_path", dense / "sparse",
        "--output_path", text, "--output_type", "TXT")
    original = camera_parameters(source_model)
    target = camera_parameters(text)
    original_images = image_cameras(source_model)
    for name, camera in image_cameras(text).items():
        photo_path = dense / "images" / name
        mask_path = work / "masks" / name.parent / (name.name + ".png")
        with Image.open(mask_path) as mask:
            rectified = Image.fromarray(rectify_mask(np.asarray(mask),
                original[original_images[name]], target[camera]))
        with Image.open(photo_path) as photo:
            if rectified.size != photo.size:
                raise ValueError(f"Rectified mask does not match image dimensions: {name}")
        fusion_path = work / "fusion-masks" / name.parent / (name.name + ".png")
        fusion_path.parent.mkdir(parents=True, exist_ok=True)
        rectified.save(fusion_path)
        rectified.save(photo_path.with_suffix(".mask.png"))


def openmvs_compatible_model(dense, colmap):
    """Make dense/sparse readable for OpenMVS InterfaceCOLMAP.

    OpenMVS 2.4 crashes (0xC0000409) on any non-PINHOLE camera in the undistorted
    model. image_undistorter leaves a camera whose distortion is exactly zero as
    SIMPLE_RADIAL k=0, so rewrite those as PINHOLE. OpenMVS also reads *.bin
    before *.txt, so the binary model is moved to dense/sparse_bin.
    COLMAP itself reads either format, so patch_match_stereo is unaffected.
    """
    sparse = dense / "sparse"
    if (sparse / "cameras.txt").is_file() and not (sparse / "cameras.bin").is_file():
        return
    tmp = dense / "sparse_txt"
    tmp.mkdir(exist_ok=True)
    run(colmap, "model_converter", "--input_path", sparse, "--output_path", tmp, "--output_type", "TXT")
    lines = []
    for line in (tmp / "cameras.txt").read_text(encoding="utf-8").splitlines():
        f = line.split()
        if (len(f) == 8 and f[1] in ("SIMPLE_RADIAL", "RADIAL") and not line.startswith("#")
                and all(float(v) == 0 for v in f[7:])):
            line = " ".join([f[0], "PINHOLE", f[2], f[3], f[4], f[4], f[5], f[6]])
        elif len(f) == 9 and f[1] == "RADIAL" and all(float(v) == 0 for v in f[7:]):
            line = " ".join([f[0], "PINHOLE", f[2], f[3], f[4], f[4], f[5], f[6]])
        lines.append(line)
    (tmp / "cameras.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    binary = dense / "sparse_bin"
    binary.mkdir(exist_ok=True)
    for b in sparse.glob("*.bin"):
        shutil.move(str(b), str(binary / b.name))
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        shutil.copy2(tmp / name, sparse / name)


def prepare(source, work, colmap):
    model = locate_export(source)
    names = image_cameras(model)
    camera_parameters(model)

    work.mkdir(parents=True)
    stage_views(source, model, work, names)
    dense = work / "dense"
    run(colmap, "image_undistorter", "--image_path", work / "images", "--input_path", model,
        "--output_path", dense, "--output_type", "COLMAP")
    add_rectified_masks(work, dense, model, colmap)
    openmvs_compatible_model(dense, colmap)
    points, colors, camera_up, _ = read_model(model)
    records = list(inputs())
    # Metashape appends a unique file number to each original frame name.
    shot_by_frame = {relative.stem: relative.parts[0] for relative, _, _ in records}
    shots = Counter(name.parts[0] if len(name.parts) > 1 else
                    shot_by_frame.get(name.stem.rsplit("_", 1)[0], "unmapped") for name in names)
    export_alignment(work, records, [(model, (points, colors, camera_up, shots))])
    report_path = work / "export" / f"{config.SHIP_NAME}_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    videos = {}
    for shot, counts in report["shots"].items():
        video = re.sub(r"_s\d+$", "", shot)
        summary = videos.setdefault(video, {"aligned": 0, "total": 0})
        for key, count in counts.items():
            summary[key] += count
    report["videos"] = videos
    report["unmapped_images"] = shots["unmapped"]
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def reconstruct(work, colmap, tools, max_pixels, texture_size, dense_engine):
    dense = work / "dense"
    export = work / "export"
    report = json.loads((export / f"{config.SHIP_NAME}_report.json").read_text(encoding="utf-8"))
    if not (dense / "stereo" / "patch-match.cfg").is_file():
        raise FileNotFoundError("Run prepare before reconstruct")
    mvs = work / "mvs"
    mvs.mkdir(exist_ok=True)
    scene = mvs / "scene.mvs"
    openmvs_compatible_model(dense, colmap)   # also fixes work folders prepared earlier
    cloud = dense / "fused.ply"
    if dense_engine == "colmap" and cloud.is_file() and (dense / "fused.ply.vis").is_file():
        # Depth maps + fusion take hours; reuse them (delete fused.ply to recompute).
        print(f"Reusing existing dense cloud {cloud}", flush=True)
    elif dense_engine == "colmap":
        run(colmap, "patch_match_stereo", "--workspace_path", dense,
            "--PatchMatchStereo.max_image_size", max_pixels, "--PatchMatchStereo.geom_consistency", 1)
        run(colmap, "stereo_fusion", "--workspace_path", dense, "--input_type", "geometric",
            "--output_path", cloud, "--StereoFusion.max_image_size", max_pixels,
            "--StereoFusion.min_num_pixels", 2, "--StereoFusion.mask_path", work / "fusion-masks")
        with cloud.open("rb") as stream:
            header = stream.read(4096).split(b"end_header", 1)[0].splitlines()
        vertex = next((line.split()[-1] for line in header if line.startswith(b"element vertex ")), b"0")
        if int(vertex) == 0 or not (dense / "fused.ply.vis").is_file():
            raise ValueError("COLMAP did not produce a nonempty cloud with visibility data")
    run(tools["InterfaceCOLMAP"], "-i", dense, "-o", scene,
        "--image-folder", dense / "images", "--working-folder", mvs,
        "--force-points", int(dense_engine == "openmvs-cpu"))
    if dense_engine == "openmvs-cpu":
        cloud = mvs / "dense.mvs"
        resolution = max_pixels if max_pixels > 0 else 16384
        run(tools["DensifyPointCloud"], "-i", scene, "-o", cloud, "--resolution-level", 0,
            "--max-resolution", resolution, "--min-resolution", min(640, resolution),
            "--number-views-fuse", 2, "--ignore-mask-label", 0, "--working-folder", mvs)
        scene = cloud
    surface = mvs / "mesh.mvs"
    run(tools["ReconstructMesh"], "-i", scene, "-o", surface, "--working-folder", mvs)
    textured = export / f"{config.SHIP_NAME}_raw.mvs"
    run(tools["TextureMesh"], "-i", scene, "--mesh-file", surface.with_suffix(".ply"),
        "-o", textured, "--export-type", "obj",
        "--ignore-mask-label", 0, "--max-texture-size", texture_size, "--working-folder", mvs)
    final = export / f"{config.SHIP_NAME}.obj"
    transform_obj(textured.with_suffix(".obj"), final, report)
    print(f"Textured model: {final}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "reconstruct", "all"))
    parser.add_argument("--source", type=Path, help="Metashape hybrid-export or native aligner source directory")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--max-image-size", type=int, default=-1,
                        help="Maximum depth image edge in pixels; -1 uses source resolution")
    parser.add_argument("--texture-size", type=int, choices=(4096, 8192, 16384), default=8192)
    parser.add_argument("--dense-engine", choices=("colmap", "openmvs-cpu"), default="colmap",
                        help="Use COLMAP CUDA depth or OpenMVS CPU fallback")
    options = parser.parse_args()
    if options.max_image_size != -1 and options.max_image_size < 64:
        parser.error("--max-image-size must be -1 or at least 64")
    if options.stage in ("prepare", "all") and options.source is None:
        parser.error("--source is required for prepare and all")
    colmap = executable("colmap", config.TOOLS_DIR / "colmap-4.2.1/bin")
    tools = {}
    if options.stage in ("reconstruct", "all"):
        openmvs = config.TOOLS_DIR / "openmvs-2.4.0-cpu/vc17/x64/Release"
        tools = {name: executable(name, openmvs) for name in
                 ("InterfaceCOLMAP", "ReconstructMesh", "TextureMesh", "DensifyPointCloud")}
    work = options.work.absolute()
    if options.stage in ("reconstruct", "all") and work.drive.startswith("\\\\"):
        parser.error("OpenMVS requires a drive-letter --work path. Map the shared folder first.")
    if options.stage in ("prepare", "all"):
        prepare(options.source.absolute(), work, colmap)
    if options.stage in ("reconstruct", "all"):
        reconstruct(work, colmap, tools, options.max_image_size, options.texture_size, options.dense_engine)


if __name__ == "__main__":
    main()
