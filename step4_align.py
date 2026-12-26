"""Align the original Turva frames across videos without Metashape."""
import argparse
from collections import Counter
import json
from itertools import combinations
from pathlib import Path
import re
import shutil

import config
from step4_colmap import executable, export_alignment, inputs, read_model, run
from step4_hybrid import image_cameras


def select_frames(records, requested_shots, limit):
    by_shot = {}
    for row in records:
        shot = row[0].parts[0]
        if not requested_shots or shot in requested_shots:
            by_shot.setdefault(shot, []).append(row)
    missing = set(requested_shots) - by_shot.keys()
    if missing:
        raise ValueError(f"Unknown or excluded shots: {', '.join(sorted(missing))}")
    selected = []
    for frames in by_shot.values():
        if not limit or len(frames) <= limit:
            selected.extend(frames)
        elif limit == 1:
            selected.append(frames[len(frames) // 2])
        else:
            selected.extend(frames[round(i * (len(frames) - 1) / (limit - 1))]
                            for i in range(limit))
    if len(selected) < 3:
        raise ValueError("At least three images are required")
    return selected


def stage_originals(source, records):
    from PIL import Image

    for name, image, mask in records:
        image_out = source / "images" / name
        mask_out = source / "masks" / name.parent / (name.name + ".png")
        image_out.parent.mkdir(parents=True, exist_ok=True)
        mask_out.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(image) as photo, Image.open(mask) as alpha:
            if photo.size != alpha.size:
                raise ValueError(f"Frame and mask dimensions differ: {name}")
            alpha.convert("L").point(lambda value: 255 if value >= 128 else 0).save(mask_out)
        shutil.copy2(image, image_out)


def video_counts(images):
    counts = Counter()
    for name in images:
        counts[re.sub(r"_s\d+$", "", name.parts[0])] += 1
    return counts


def describe(model):
    images = image_cameras(model)
    counts = video_counts(images)
    # A long shot should not automatically outweigh registration across several videos.
    return sum(min(count, 40) for count in counts.values()), len(images), dict(counts)


def shared_video_tracks(model):
    # COLMAP image IDs are the keys stored in each point's observation track.
    video_by_id = {}
    is_pose = True
    with (model / "images.txt").open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            if is_pose and line.strip():
                row = line.split(maxsplit=9)
                shot = row[9].split("/")[0]
                video_by_id[int(row[0])] = re.sub(r"_s\d+$", "", shot)
            is_pose = not is_pose
    counts = Counter()
    with (model / "points3D.txt").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            row = line.split()
            if float(row[7]) > 2:
                continue
            videos = {video_by_id[int(index)] for index in row[8::2]}
            counts.update(combinations(sorted(videos), 2))
    return [{"videos": list(pair), "tracks": count} for pair, count in counts.most_common()]


def smart_pairs(records, window=10, key_every=4):
    """Image pairs: neighbours within a shot, plus keyframes across all other shots.

    Exhaustive matching grows quadratically (1,167 frames = 680k pairs); this
    keeps the cross-video links, which are the hard part, at a fraction of the cost.
    """
    by_shot = {}
    for name, _, _ in records:
        by_shot.setdefault(name.parts[0], []).append(name.as_posix())
    pairs = set()
    keys = []
    for frames in by_shot.values():
        frames.sort()
        for i, a in enumerate(frames):
            for b in frames[i + 1:i + 1 + window]:
                pairs.add((a, b))
        step = max(1, min(key_every, len(frames) // 3 or 1))
        keys.append(frames[::step])
    for i, ka in enumerate(keys):
        for kb in keys[i + 1:]:
            for a in ka:
                for b in kb:
                    pairs.add((a, b))
    return sorted(pairs)


def align(work, records, colmap, gpu, max_size, features, matcher="sift", pairs="exhaustive",
          mapper="incremental", reuse_db=None, fast_ba=False):
    source = work / "source"
    work.mkdir(parents=True)
    stage_originals(source, records)
    database = work / "features.db"
    if reuse_db:
        # Earlier run with the same feature/matcher settings: COLMAP skips images
        # that already have features and pairs that are already matched.
        shutil.copy2(reuse_db, database)
        print(f"Reusing features and matches from {reuse_db}", flush=True)
    sparse = work / "components"
    sparse.mkdir()
    if matcher == "aliked":
        # Learned features + LightGlue: far more robust than SIFT across the
        # lighting, season and zoom differences between the source videos.
        extract = ["--FeatureExtraction.type", "ALIKED_N16ROT",
                   "--AlikedExtraction.max_num_features", features,
                   "--AlikedExtraction.min_score", 0.1]
        match = ["--FeatureMatching.type", "ALIKED_LIGHTGLUE"]
    else:
        extract = ["--SiftExtraction.max_num_features", features]
        match = ["--FeatureMatching.guided_matching", 1]
    run(colmap, "feature_extractor", "--image_path", source / "images",
        "--database_path", database, "--ImageReader.mask_path", source / "masks",
        "--ImageReader.camera_model", "SIMPLE_RADIAL", "--ImageReader.single_camera_per_folder", 1,
        "--FeatureExtraction.use_gpu", gpu, "--FeatureExtraction.max_image_size", max_size,
        *extract)
    # filter_stationary_matches drops burned-in TV logos and overlays inside the masks.
    common = ["--database_path", database, "--FeatureMatching.use_gpu", gpu,
              "--TwoViewGeometry.filter_stationary_matches", 1, *match]
    if pairs == "smart":
        pair_list = smart_pairs(records)
        pair_file = work / "pairs.txt"
        pair_file.write_text("".join(f"{a} {b}\n" for a, b in pair_list), encoding="utf-8")
        print(f"Matching {len(pair_list)} image pairs (smart selection)", flush=True)
        run(colmap, "matches_importer", "--match_list_path", pair_file, "--match_type", "pairs",
            *common)
    else:
        run(colmap, "exhaustive_matcher", *common)
    if mapper == "global":
        # Global SfM: rotation averaging + global positioning + BA, on the GPU.
        # Far faster than adding cameras one at a time for ~1,000+ frames.
        run(colmap, "global_mapper", "--database_path", database, "--image_path", source / "images",
            "--output_path", sparse, "--GlobalMapper.min_model_size", 3,
            "--GlobalMapper.gp_use_gpu", gpu, "--GlobalMapper.ba_ceres_use_gpu", gpu)
    else:
        fast = []
        if fast_ba:
            # Bundle adjustment on the GPU, fewer full (global) BA rounds and no
            # redundant points in them: the full BA dominates runtime past ~700 frames.
            fast = ["--Mapper.ba_use_gpu", gpu, "--Mapper.ba_global_frames_ratio", 1.3,
                    "--Mapper.ba_global_points_ratio", 1.3,
                    "--Mapper.ba_global_ignore_redundant_points3D", 1,
                    "--Mapper.ba_global_max_num_iterations", 50]
        run(colmap, "mapper", "--database_path", database, "--image_path", source / "images",
            "--output_path", sparse, "--Mapper.min_model_size", 3,
            "--Mapper.filter_max_reproj_error", 3, *fast)

    candidates = []
    diagnostics = []
    for component in sorted(sparse.iterdir()):
        if not (component / "images.bin").is_file():
            continue
        text = work / "component-text" / component.name
        text.mkdir(parents=True)
        run(colmap, "model_converter", "--input_path", component, "--output_path", text,
            "--output_type", "TXT")
        score, registered, counts = describe(text)
        if registered >= 3:
            candidates.append((score, registered, component, text))
            diagnostics.append({"component": component.name, "registered": registered,
                                "videos": counts, "coverage_score": score})
    if not candidates:
        raise ValueError("COLMAP found no connected component with at least three cameras")

    _, _, best, best_text = max(candidates, key=lambda model: model[:2])
    recovered = work / "recovered"
    recovered.mkdir()
    run(colmap, "image_registrator", "--database_path", database, "--input_path", best,
        "--output_path", recovered)
    refined = work / "refined"
    refined.mkdir()
    run(colmap, "point_triangulator", "--database_path", database, "--image_path", source / "images",
        "--input_path", recovered, "--output_path", refined, "--clear_points", 0,
        "--Mapper.filter_max_reproj_error", 2)

    refined_text = work / "refined-text"
    refined_text.mkdir()
    run(colmap, "model_converter", "--input_path", refined, "--output_path", refined_text,
        "--output_type", "TXT")
    before = read_model(best_text)
    after = read_model(refined_text)
    # Keep the original solution if recovery hurt sparse support or registered coverage.
    chosen = refined_text
    if describe(refined_text)[:2] < describe(best_text)[:2] or len(after[0]) < max(10, len(before[0]) // 2):
        chosen = best_text
    destination = source / "sparse" / "0"
    shutil.copytree(chosen, destination)
    export_alignment(work, records, [(destination, read_model(destination))])
    report_path = work / "export" / f"{config.SHIP_NAME}_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["alignment_engine"] = "COLMAP"
    report["components"] = diagnostics
    report["registered_by_video_before_recovery"] = describe(best_text)[2]
    report["registered_by_video"] = describe(destination)[2]
    report["recovery_kept"] = chosen == refined_text
    report["cross_video_tracks"] = shared_video_tracks(destination)
    if len(report["registered_by_video"]) > 1 and not report["cross_video_tracks"]:
        report["warnings"].append("No low-error tie point links distinct source videos directly.")
    if len(diagnostics) > 1:
        report["warnings"].append("Several components were found. Dense reconstruction uses one component.")
    if len(report["registered_by_video"]) < 2:
        report["warnings"].append("Only one source video registered in the selected component.")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Alignment handoff: {source}")
    print(f"Registered frames by video: {report['registered_by_video']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--shot", action="append", default=[], help="Limit a test to this shot; repeatable")
    parser.add_argument("--limit-per-shot", type=int, default=0, help="Evenly sample each shot for a test")
    parser.add_argument("--max-image-size", type=int, default=-1, help="-1 uses original size")
    parser.add_argument("--matcher", choices=("sift", "aliked"), default="sift",
                        help="sift: classic SIFT; aliked: learned ALIKED features + LightGlue (GPU)")
    parser.add_argument("--features", type=int, default=None,
                        help="Feature limit per frame (default 16000 for SIFT, 4096 for ALIKED)")
    parser.add_argument("--pairs", choices=("exhaustive", "smart"), default=None,
                        help="exhaustive: all pairs; smart: shot neighbours + cross-shot keyframes "
                             "(default smart for ALIKED, exhaustive for SIFT)")
    parser.add_argument("--mapper", choices=("incremental", "global"), default="incremental",
                        help="incremental: classic CPU mapper; global: COLMAP global mapper on the GPU")
    parser.add_argument("--reuse-db", type=Path,
                        help="features.db of an earlier run with the same matcher, to skip finished work")
    parser.add_argument("--fast-ba", action="store_true",
                        help="Incremental mapper: bundle adjustment on the GPU, fewer/lighter global BA")
    options = parser.parse_args()
    if options.pairs is None:
        options.pairs = "smart" if options.matcher == "aliked" else "exhaustive"
    if options.features is None:
        options.features = 4096 if options.matcher == "aliked" else 16000
    if options.limit_per_shot < 0 or options.features < 1 or (
            options.max_image_size != -1 and options.max_image_size < 64):
        parser.error("Invalid sampling, image-size or feature limit")
    if options.matcher == "aliked":
        # COLMAP's ONNX CUDA backend needs the CUDA 12 cuBLAS/cuDNN DLLs; the
        # project's PyTorch (cu12x) ships them.
        import os
        import sys
        # The running interpreter's environment (works when the .venv is used from other folders).
        torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
        if (torch_lib / "cublasLt64_12.dll").is_file():
            os.environ["PATH"] = f"{torch_lib}{os.pathsep}{os.environ.get('PATH', '')}"
        elif not options.cpu:
            print("WARNING: CUDA 12 cuBLAS not found; ALIKED may fall back to CPU or fail.")
    records = select_frames(inputs(), options.shot, options.limit_per_shot)
    colmap = executable("colmap", config.TOOLS_DIR / "colmap-4.2.1/bin")
    align(options.work.absolute(), records, colmap, int(not options.cpu),
          options.max_image_size, options.features, options.matcher, options.pairs,
          options.mapper, options.reuse_db.absolute() if options.reuse_db else None,
          options.fast_ba)


if __name__ == "__main__":
    main()
