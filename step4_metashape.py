"""Step 4: build the Turva model in Metashape Pro, fully scripted.

  python step4_metashape.py align   load frames + masks, align, scale, orient
  python step4_metashape.py mesh    depth maps, mesh, texture, export
  python step4_metashape.py all     both (default)

Inside the Metashape program itself (uses that installation's activation,
e.g. in the VM):  metashape.exe -r step4_metashape.py align
See run_in_vm.ps1.

After 'align' you can open work/turva.psx in Metashape to inspect the cameras
and the sparse point cloud before spending hours on the mesh.

Automatic referencing:
  * tie points are found and matched automatically, only on the ship (masks);
  * every video shot gets its own lens calibration (unknown phones/zoom);
  * points that never move in the frame (TV logos, overlays) are discarded;
  * scale and orientation are set automatically: X = bow-stern axis scaled to
    the known length, Z = up (from the average camera up direction).
"""
import json
import os
import sys
from pathlib import Path

# When started via "metashape.exe -r", the script folder is not on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
# numpy for Metashape's bundled Python (it ships without it)
sys.path.append(str(Path(__file__).resolve().parent / "ms_pylib"))

import numpy as np  # noqa: E402

import config  # noqa: E402

os.environ.setdefault("agisoft_LICENSE", config.METASHAPE_LICENSE_DIR)
import Metashape  # noqa: E402  (must come after setting the license path)

PROJECT = config.WORK_DIR / "turva.psx"


def require_license():
    if not Metashape.app.activated:
        sys.exit("Metashape Pro is not activated. Open Metashape Pro > Help > Activate Product "
                 "(license key or 30-day trial), then run this again.")


def load(chunk, manifest):
    for shot, frames in manifest.items():
        if shot in config.REJECT_SHOTS:
            continue
        if config.USE_SHOTS is not None and shot not in config.USE_SHOTS:
            continue
        paths = [str(config.FRAME_DIR / shot / f) for f in frames]
        before = {c.key for c in chunk.cameras}
        chunk.addPhotos(paths, load_reference=False)
        # chunk.cameras is sorted by label, so pick the new ones by key, not by position
        cams = [c for c in chunk.cameras if c.key not in before]
        if not cams:
            continue
        sensor = chunk.addSensor(cams[0].sensor)
        sensor.label = shot
        sensor.fixed_params = config.LENS_FIXED_PARAMS
        for c in cams:
            c.sensor = sensor
        chunk.generateMasks(
            path=str(config.MASK_DIR / shot / "{filename}_mask.png"),
            masking_mode=Metashape.MaskingModeFile,
            cameras=cams,
        )
        if len(cams) != len(paths):
            print(f"[load] WARNING {shot}: {len(paths)} paths but {len(cams)} new cameras")
        print(f"[load] {shot}: {len(cams)} frames")
    for s in list(chunk.sensors):        # drop the default sensors left empty
        if not any(c.sensor == s for c in chunk.cameras):
            chunk.remove([s])


def optimize(chunk):
    chunk.optimizeCameras(fit_f=True, fit_cx=True, fit_cy=True, fit_k1=True, fit_k2=False,
                          fit_k3=False, fit_k4=False, fit_p1=False, fit_p2=False,
                          fit_b1=False, fit_b2=False)


def report_links(chunk):
    """Tie points shared between shots: shows whether the shots really form one model."""
    tp = chunk.tie_points
    valid = {p.track_id for p in tp.points if p.valid}
    shots = {}
    for c in chunk.cameras:
        if c.transform is None:
            continue
        tracks = {pr.track_id for pr in tp.projections[c]} & valid
        shots.setdefault(c.sensor.label, set()).update(tracks)
    names = sorted(shots)
    print("[links] tie points shared between shots (>= 10):")
    for i, a in enumerate(names):
        links = sorted(((len(shots[a] & shots[b]), b) for b in names if b != a), reverse=True)
        txt = ", ".join(f"{b}:{n}" for n, b in links if n >= 10) or "NONE"
        print(f"   {a} ({len(shots[a])} pts) -> {txt}")
    for s_ in chunk.sensors:
        print(f"[lens] {s_.label}: f={s_.calibration.f:.0f}px k1={s_.calibration.k1:.3f}")


def align(chunk):
    chunk.matchPhotos(
        downscale=1,
        generic_preselection=True,
        reference_preselection=False,
        filter_mask=True,
        mask_tiepoints=False,   # masks on key points only; True (tie points) made every test shot fail to align
        filter_stationary_points=True,
        keypoint_limit=config.KEYPOINT_LIMIT,
        tiepoint_limit=config.TIEPOINT_LIMIT,
        keep_keypoints=True,
        guided_matching=True,
    )
    chunk.alignCameras(adaptive_fitting=False)   # uses sensor.fixed_params
    # second chance for cameras that did not align the first time
    loose = [c for c in chunk.cameras if c.transform is None]
    if loose:
        try:
            chunk.alignCameras(cameras=loose, reset_alignment=False, adaptive_fitting=False)
        except Exception as e:
            print(f"[align] second pass for {len(loose)} cameras: {e}")
    optimize(chunk)
    # remove badly fitting tie points, then refine once more
    f = Metashape.TiePoints.Filter()
    f.init(chunk, criterion=Metashape.TiePoints.Filter.ReprojectionError)
    f.removePoints(1.0)
    optimize(chunk)
    ok = sum(c.transform is not None for c in chunk.cameras)
    print(f"[align] {ok}/{len(chunk.cameras)} frames aligned")
    per_shot = {}
    for c in chunk.cameras:
        a, n = per_shot.get(c.sensor.label, (0, 0))
        per_shot[c.sensor.label] = (a + (c.transform is not None), n + 1)
    for k, (a, n) in sorted(per_shot.items()):
        print(f"   {k}: {a}/{n}")
    report_links(chunk)


def scale_and_orient(chunk):
    pts = np.array([[p.coord[0] / p.coord[3], p.coord[1] / p.coord[3], p.coord[2] / p.coord[3]]
                    for p in chunk.tie_points.points if p.valid])
    cams = [c for c in chunk.cameras if c.transform is not None]
    up_cam = np.mean([np.array(list(c.transform.mulv(Metashape.Vector([0, -1, 0])))) for c in cams], axis=0)
    up_cam /= np.linalg.norm(up_cam)

    # Same streak-resistant frame and core-based size as the COLMAP route
    # (plain PCA + percentiles swapped length and beam on this footage).
    from step4_colmap import core_extent, ship_frame
    R, center, core = ship_frame(pts, np.asarray([up_cam] * 2))
    local = (pts[core] - center) @ R.T
    lo, hi = np.percentile(local, [0.5, 99.5], axis=0)
    length, beam, height = hi - lo
    sized = core_extent(local)
    if sized:
        length, beam = sized
    s = config.SHIP_LENGTH_M / length
    ratio = length / beam
    expected = config.SHIP_LENGTH_M / config.SHIP_BEAM_M
    print(f"[scale] model extent L:B:H = {length:.3f}:{beam:.3f}:{height:.3f} (internal units)")
    print(f"[scale] scale factor {s:.4f}; beam after scaling = {beam * s:.1f} m "
          f"(expected ~{config.SHIP_BEAM_M} m), L/B {ratio:.2f} vs {expected:.2f}")
    if abs(ratio / expected - 1) > 0.10:
        print("[scale] WARNING: proportions are >10% off. Bow or stern may be missing, "
              "or other objects survived masking. Check the sparse cloud in the GUI.")

    M = np.eye(4)
    M[:3, :3] = s * R
    M[:3, 3] = -s * R @ center
    # shift so that the lowest points (waterline) are at z = 0 and midship at x = 0
    M[2, 3] -= lo[2] * s
    M[0, 3] -= (lo[0] + hi[0]) / 2 * s
    M[1, 3] -= (lo[1] + hi[1]) / 2 * s
    chunk.transform.matrix = Metashape.Matrix(M.tolist())
    chunk.resetRegion()


def mesh(chunk):
    chunk.buildDepthMaps(downscale=config.DEPTH_DOWNSCALE, filter_mode=Metashape.MildFiltering)
    chunk.buildModel(source_data=Metashape.DepthMapsData, surface_type=Metashape.Arbitrary,
                     face_count=Metashape.HighFaceCount, vertex_colors=True)
    chunk.buildUV(mapping_mode=Metashape.GenericMapping, texture_size=8192)
    chunk.buildTexture(texture_size=8192, ghosting_filter=True)


def export(chunk):
    out = config.WORK_DIR / "export"
    out.mkdir(exist_ok=True)
    chunk.exportPointCloud(str(out / "turva_tiepoints.ply"), source_data=Metashape.TiePointsData)
    if chunk.model:
        chunk.exportModel(str(out / "turva.obj"))
    chunk.exportReport(str(out / "turva_report.pdf"), title="VL Turva")
    print(f"[export] {out}")


class _Tee:
    """Copy print() output to a log file (stdout of metashape.exe -r is not visible)."""

    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, "a", encoding="utf-8", buffering=1)

    def write(self, s):
        if self.stream:
            try:
                self.stream.write(s)
            except Exception:
                pass
        self.file.write(s)

    def flush(self):
        if self.stream:
            try:
                self.stream.flush()
            except Exception:
                pass
        self.file.flush()


def main():
    args = [a for a in sys.argv[1:] if a in ("align", "mesh", "all", "hybrid", "handover")]
    stage = args[0] if args else os.environ.get("TURVA_STAGE", "all")
    config.WORK_DIR.mkdir(parents=True, exist_ok=True)
    sys.stdout = _Tee(sys.stdout, config.WORK_DIR / f"step4_{stage}.log")
    sys.stderr = sys.stdout
    import time
    print(f"[run] started {time.strftime('%Y-%m-%d %H:%M:%S')}, Metashape {Metashape.app.version}")
    try:
        run(stage)
        print(f"[run] finished {time.strftime('%Y-%m-%d %H:%M:%S')}")
    except BaseException:
        import traceback
        traceback.print_exc()
        print("[run] FAILED")
    finally:
        sys.stdout.flush()
        # started from run_in_vm.ps1 via "metashape.exe -r": close the window when done
        if os.environ.get("TURVA_QUIT") == "1":
            Metashape.app.quit()


def run(stage):
    require_license()
    try:   # use every GPU (host: RTX 3080); the VM has none and falls back to CPU
        gpus = Metashape.app.enumGPUDevices()
        if gpus:
            Metashape.app.gpu_mask = (1 << len(gpus)) - 1
        names = [g.get("name", str(g)) if isinstance(g, dict) else str(g) for g in gpus]
        print(f"[run] GPUs: {names or 'none, CPU only'}")
    except Exception as e:
        print(f"[run] GPU setup skipped: {e}")
    print(f"[run] stage={stage} work={config.WORK_DIR} depth_downscale={config.DEPTH_DOWNSCALE}")
    config.WORK_DIR.mkdir(parents=True, exist_ok=True)
    doc = Metashape.Document()
    if stage in ("align", "all", "hybrid"):
        manifest = json.loads(config.MANIFEST.read_text())
        if os.environ.get("TURVA_LIMIT"):   # smoke test: first N shots, 15 frames each
            n = int(os.environ["TURVA_LIMIT"])
            manifest = {k: v[:15] for k, v in list(manifest.items())[:n]}
        if os.environ.get("TURVA_TEST_SHOT"):
            shot = os.environ["TURVA_TEST_SHOT"]
            frames = manifest[shot]
            manifest = {shot: frames[::max(1, len(frames) // 20)][:20]}
        doc.save(str(PROJECT))
        chunk = doc.addChunk()
        chunk.label = "Turva"
        load(chunk, manifest)
        doc.save()
        align(chunk)
        scale_and_orient(chunk)
        doc.save()
    else:
        doc.open(str(PROJECT))
        chunk = doc.chunk
    if stage in ("hybrid", "handover"):
        output = config.WORK_DIR / "hybrid-export"
        output.mkdir(exist_ok=False)
        chunk.exportCameras(
            str(output / "cameras.txt"), format=Metashape.CamerasFormatColmap,
            save_points=True, save_images=True, save_masks=True, convert_to_pinhole=False,
            image_path="{filename}_{filenum}.png", binary=False,
        )
        print(f"[hybrid export] {output}")
        return
    if stage in ("mesh", "all"):
        mesh(chunk)
        doc.save()
    export(chunk)
    doc.save()


main()  # also runs under "metashape.exe -r", where __name__ may differ
