"""Standalone masked reconstruction for the existing Turva manifest."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess

import config


def inputs():
    manifest = json.loads(config.MANIFEST.read_text(encoding="utf-8"))
    for shot, frames in manifest.items():
        if shot in config.REJECT_SHOTS:
            continue
        if Path(shot).name != shot:
            raise ValueError(f"Invalid shot folder: {shot}")
        for frame in frames:
            if Path(frame).name != frame:
                raise ValueError(f"Invalid frame name: {frame}")
            relative = Path(shot, frame)
            image = config.FRAME_DIR / relative
            mask = config.MASK_DIR / shot / f"{image.stem}_mask.png"
            if not image.is_file() or not mask.is_file():
                raise FileNotFoundError(f"Missing input for {relative}: {image} or {mask}")
            yield relative, image, mask


def run(tool, *args):
    command = [str(tool), *map(str, args)]
    print(subprocess.list2cmdline(command), flush=True)
    # The Windows COLMAP package may supply a batch launcher for its DLL search path.
    subprocess.run(command, check=True)


def stage_images(work, records):
    from PIL import Image

    for relative, source, mask in records:
        image_out = work / "images" / relative
        mask_out = work / "masks" / relative.parent / (relative.name + ".png")
        image_out.parent.mkdir(parents=True, exist_ok=True)
        mask_out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as photo, Image.open(mask) as alpha:
            photo = photo.convert("RGB")
            alpha = alpha.convert("L")
            if photo.size != alpha.size:
                raise ValueError(f"Mask size differs from image: {relative}")
            alpha = alpha.point(lambda value: 255 if value >= 128 else 0)
            # Give the dense stage the same foreground-only input.
            foreground = Image.new("RGB", photo.size)
            foreground.paste(photo, mask=alpha)
            if image_out.suffix.lower() in (".jpg", ".jpeg"):
                foreground.save(image_out, quality=95)
            else:
                foreground.save(image_out)
            alpha.save(mask_out)


def read_model(folder):
    import numpy as np

    points = []
    colors = []
    for line in (folder / "points3D.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            row = line.split()
            if float(row[7]) <= 1.0:
                points.append([float(value) for value in row[1:4]])
                colors.append([int(value) for value in row[4:7]])
    registered = Counter()
    camera_up = []
    pose_row = True
    with (folder / "images.txt").open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            if pose_row and line.strip():
                row = line.split(maxsplit=9)
                w, x, y, z = map(float, row[1:5])
                # World-to-camera rotation. Negative second row is camera up in world space.
                camera_up.append([-2 * (x*y + w*z), -(1 - 2 * (x*x + z*z)), -2 * (y*z - w*x)])
                registered[row[9].replace("\\", "/").split("/")[0]] += 1
            pose_row = not pose_row
    return np.asarray(points), colors, np.asarray(camera_up), registered


def main_cluster(points, min_count=3):
    """Mask of the points in the largest dense, connected voxel cluster.

    Stray triangulations (thin streaks far from the ship) otherwise dominate the
    principal axes and the percentile extents, which swaps length and beam.
    """
    import numpy as np

    lo, hi = np.percentile(points, [5, 95], axis=0)
    voxel = max(float(np.linalg.norm(hi - lo)) / 100.0, 1e-9)
    keys = np.floor(points / voxel).astype(np.int64)
    unique, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    dense = {tuple(k): i for i, k in enumerate(unique) if counts[i] >= min_count}
    seen, best = set(), []
    offsets = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for start in dense:
        if start in seen:
            continue
        seen.add(start)
        stack, group = [start], []
        while stack:
            k = stack.pop()
            group.append(dense[k])
            for o in offsets:
                n = (k[0] + o[0], k[1] + o[1], k[2] + o[2])
                if n in dense and n not in seen:
                    seen.add(n)
                    stack.append(n)
        if counts[group].sum() > counts[best].sum() if best else True:
            best = group
    keep = np.zeros(len(unique), dtype=bool)
    keep[best] = True
    return keep[inverse]


def _robust_plane(xy, keep=0.8, rounds=15):
    """Trimmed 2D location/covariance: ignores sparse streaks that dominate plain PCA."""
    import numpy as np

    center = np.median(xy, axis=0)
    cov = np.cov((xy - center).T)
    for _ in range(rounds):
        d = xy - center
        d2 = np.einsum("ij,jk,ik->i", d, np.linalg.pinv(cov), d)
        inl = d2 <= np.quantile(d2, keep)
        center = xy[inl].mean(axis=0)
        cov = np.cov((xy[inl] - center).T)
    d = xy - center
    d2 = np.einsum("ij,jk,ik->i", d, np.linalg.pinv(cov), d)
    # Consistency-correct the trimmed covariance (median of chi2(2) is 1.386) and
    # keep everything inside the 99.9% ellipse (chi2(2) = 13.8).
    d2 *= 1.386 / max(np.median(d2), 1e-12)
    return center, cov, d2 <= 13.8


def ship_frame(points, camera_up):
    """Robust ship axes: Z = up, X = bow-stern, from a streak-resistant horizontal fit."""
    import numpy as np

    up = camera_up.mean(axis=0)
    if np.linalg.norm(up) < 0.1:
        raise ValueError("Registered cameras disagree on the up direction")
    up /= np.linalg.norm(up)
    helper = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(up, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    _, _, core = _robust_plane(points @ np.stack((e1, e2)).T)
    pts = points[core]
    center = np.median(pts, axis=0)
    # Snap the vertical to the core cloud's own axis when that clearly agrees with
    # the cameras (camera tilt biases the average up direction slightly).
    _, _, axes = np.linalg.svd(pts - center, full_matrices=False)
    best = axes[np.argmax(abs(axes @ up))]
    z = best if abs(best @ up) > 0.95 else up
    if z @ up < 0:
        z = -z
    e1 = e1 - (e1 @ z) * z
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(z, e1)
    _, cov, core2 = _robust_plane(pts @ np.stack((e1, e2)).T)
    vals, vecs = np.linalg.eigh(cov)
    major = vecs[:, np.argmax(vals)]
    x = major[0] * e1 + major[1] * e2
    x /= np.linalg.norm(x)
    core[np.flatnonzero(core)[~core2]] = False
    return np.stack((x, np.cross(z, x), z)), center, core


def core_extent(local, cells=200, min_points=5):
    """Length (x) and median beam (y) of the dense core in ship coordinates.

    Uses a top-view occupancy grid (cell = 1/cells of the rough length, >= min_points
    per cell), so the sparse halo of noisy points does not inflate either value.
    Returns None when the cloud is too sparse for a core.
    """
    import numpy as np

    x, y = local[:, 0], local[:, 1]
    cell = float(np.ptp(np.percentile(x, [0.5, 99.5]))) / cells
    if cell <= 0:
        return None
    ix = np.floor((x - x.min()) / cell).astype(int)
    iy = np.floor((y - y.min()) / cell).astype(int)
    counts = np.zeros((ix.max() + 1, iy.max() + 1), dtype=int)
    np.add.at(counts, (ix, iy), 1)
    occ = counts >= min_points
    rows = np.flatnonzero(occ.any(axis=1))
    if len(rows) < cells // 4:
        return None
    widths = [(np.ptp(np.flatnonzero(occ[r])) + 1) * cell for r in rows]
    return (rows.max() - rows.min() + 1) * cell, float(np.median(widths))


def export_alignment(work, records, models):
    import numpy as np

    selected, data = max(models, key=lambda item: (sum(item[1][3].values()), len(item[1][0])))
    points, colors, camera_up, registered = data
    if len(points) < 10 or len(camera_up) < 2:
        raise ValueError("Too few registered cameras or low-error points to estimate scale")
    rotation, center, core = ship_frame(points, camera_up)
    outliers = int((~core).sum())
    points = points[core]
    colors = [c for c, k in zip(colors, core) if k]
    local = (points - center) @ rotation.T
    low, high = np.percentile(local, [0.5, 99.5], axis=0)
    length, beam, _ = high - low
    if min(length, beam) <= 0:
        raise ValueError("Degenerate alignment extent")
    # Prefer the dense core: the percentile extents include the noise halo.
    core = core_extent(local)
    measure = "percentile 0.5-99.5"
    if core:
        length, beam = core
        measure = "dense core (top-view occupancy grid)"
    scale = config.SHIP_LENGTH_M / length
    origin = np.array([*(low[:2] + high[:2]) / 2, low[2]])
    translation = -(rotation @ center + origin) * scale
    export = work / "export"
    export.mkdir()
    with (export / f"{config.SHIP_NAME}_tiepoints.ply").open("w", encoding="ascii") as stream:
        stream.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n")
        stream.write("property float x\nproperty float y\nproperty float z\n")
        stream.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for xyz, rgb in zip((local - origin) * scale, colors):
            stream.write(" ".join(map(str, [*xyz, *rgb])) + "\n")
    shots = Counter(relative.parts[0] for relative, _, _ in records)
    warnings = []
    if abs(beam * scale / config.SHIP_BEAM_M - 1) > 0.10:
        warnings.append("Estimated beam differs by more than 10%; check coverage and alignment.")
    if len(models) > 1:
        warnings.append("Multiple components reconstructed; only the largest was selected.")
    report = dict(model=selected.name, components=len(models), tie_points=len(points),
                  outlier_points_removed=outliers, size_measure=measure,
                  length_beam_ratio=float(length / beam),
                  shots={shot: dict(aligned=registered[shot], total=count)
                         for shot, count in sorted(shots.items())},
                  scale=float(scale), length_m=config.SHIP_LENGTH_M, beam_m=float(beam * scale),
                  rotation=rotation.tolist(), translation=translation.tolist(),
                  z_reference="Lower sparse-point percentile; approximate waterline",
                  warnings=warnings)
    (export / f"{config.SHIP_NAME}_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def align(work, records, colmap, gpu, guided):
    if work.exists():
        raise ValueError(f"Choose a fresh --work directory for align: {work}")
    work.mkdir(parents=True)
    stage_images(work, records)
    database = work / "features.db"
    sparse = work / "sparse"
    sparse.mkdir()
    run(colmap, "feature_extractor", "--database_path", database, "--image_path", work / "images",
        "--ImageReader.mask_path", work / "masks", "--ImageReader.single_camera_per_folder", 1,
        "--FeatureExtraction.use_gpu", gpu)
    run(colmap, "exhaustive_matcher", "--database_path", database,
        "--FeatureMatching.use_gpu", gpu, "--FeatureMatching.guided_matching", int(guided))
    run(colmap, "mapper", "--database_path", database, "--image_path", work / "images",
        "--output_path", sparse)
    models = []
    for model in sorted(sparse.iterdir()):
        if not model.is_dir() or not (model / "images.bin").is_file():
            continue
        output = work / "text" / model.name
        output.mkdir(parents=True)
        run(colmap, "model_converter", "--input_path", model, "--output_path", output,
            "--output_type", "TXT")
        models.append((model, read_model(output)))
    if not models:
        raise ValueError("COLMAP did not reconstruct a connected component")
    export_alignment(work, records, models)


def transform_obj(source, destination, report):
    import numpy as np

    rotation = np.asarray(report["rotation"])
    translation = np.asarray(report["translation"])
    with source.open(encoding="utf-8") as src, destination.open("w", encoding="utf-8") as dst:
        for line in src:
            fields = line.split()
            if fields and fields[0] in ("v", "vn"):
                vector = rotation @ np.asarray(fields[1:4], dtype=float)
                if fields[0] == "v":
                    vector = vector * report["scale"] + translation
                line = " ".join([fields[0], *map(str, vector), *fields[4:]]) + "\n"
            dst.write(line)


def mesh(work, colmap, tools, quality, min_fusion_views):
    export = work / "export"
    report = json.loads((export / f"{config.SHIP_NAME}_report.json").read_text(encoding="utf-8"))
    mvs = work / "mvs"
    mvs.mkdir()
    dense = mvs / "undistorted"
    scene = mvs / "scene.mvs"
    cloud = mvs / "dense.mvs"
    surface = mvs / "mesh.mvs"
    run(colmap, "image_undistorter", "--image_path", work / "images", "--input_path",
        work / "sparse" / report["model"], "--output_path", dense, "--output_type", "COLMAP")
    run(tools["InterfaceCOLMAP"], "-i", dense, "-o", scene, "--image-folder", dense / "images")
    run(tools["DensifyPointCloud"], "-i", scene, "-o", cloud, "--resolution-level", quality,
        "--number-views-fuse", min_fusion_views, "--working-folder", mvs)
    run(tools["ReconstructMesh"], "-i", cloud, "-o", surface, "--working-folder", mvs)
    textured = export / f"{config.SHIP_NAME}_raw.mvs"
    run(tools["TextureMesh"], "-i", surface, "-o", textured, "--export-type", "obj",
        "--working-folder", mvs)
    transform_obj(textured.with_suffix(".obj"), export / f"{config.SHIP_NAME}.obj", report)
    print(f"Mesh, materials and texture files: {export}")


def executable(name, folder=None):
    if folder:
        candidates = [folder / name, folder / (name + ".exe"), folder / (name + ".bat")]
        result = next((path for path in candidates if path.is_file()), None)
    else:
        result = shutil.which(name)
    if not result:
        raise FileNotFoundError(f"Could not find {name}. Supply its directory or put it on PATH.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "align", "mesh", "all"))
    parser.add_argument("--work", type=Path, default=config.ROOT / "work-colmap")
    parser.add_argument("--colmap-dir", type=Path)
    parser.add_argument("--openmvs-dir", type=Path)
    parser.add_argument("--cpu", action="store_true", help="Use CPU for COLMAP feature processing")
    parser.add_argument("--quality", type=int, choices=range(4), default=1,
                        help="OpenMVS resolution level: 0 full, 1 half, 2 quarter, 3 eighth")
    parser.add_argument("--no-guided-matching", action="store_true",
                        help="Disable COLMAP geometry-guided matching for comparison")
    parser.add_argument("--min-fusion-views", type=int, choices=range(2, 9), default=2,
                        help="Minimum agreeing views for OpenMVS depth fusion")
    options = parser.parse_args()
    records = list(inputs()) if options.stage != "mesh" else []
    if options.stage == "check":
        print(f"{len(records)} image/mask pairs in {len({r.parts[0] for r, _, _ in records})} shots")
        return
    bundled_colmap = config.TOOLS_DIR / "colmap-4.2.1" / "bin"
    bundled_openmvs = config.TOOLS_DIR / "openmvs-2.4.0"
    colmap_dir = options.colmap_dir or (bundled_colmap if bundled_colmap.is_dir() else None)
    openmvs_dir = options.openmvs_dir or (bundled_openmvs if bundled_openmvs.is_dir() else None)
    colmap = executable("colmap", colmap_dir)
    tools = {}
    if options.stage in ("mesh", "all"):
        tools = {name: executable(name, openmvs_dir) for name in
                 ("InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "TextureMesh")}
    work = options.work.resolve()
    if options.stage in ("align", "all"):
        align(work, records, colmap, int(not options.cpu), not options.no_guided_matching)
    if options.stage in ("mesh", "all"):
        mesh(work, colmap, tools, options.quality, options.min_fusion_views)


if __name__ == "__main__":
    main()
