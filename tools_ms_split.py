"""Split video chunks of the per-shot Metashape project at frame-number gaps and align each piece on its own.

    python tools_ms_split.py <project.psx> <rs-project.rsproj> <cp_measurements.csv> <gcp.csv> <shot> [<shot> ...] [gap=10]

A shot's frames are cut where the frame number jumps by more than <gap>; every piece (>= 2 frames) becomes a
chunk "<shot>#<first>-<last>", aligned and fitted to the markers like tools_ms_pershot.py align. The old chunk
is removed. Prints the report afterwards.
"""
import re
import sys
from pathlib import Path

import Metashape
import tools_ms_pershot as P


def main(psx, rsproj, cp_csv, gcp_csv, *shots):
    gap = int(next((s.split("=")[1] for s in shots if s.startswith("gap=")), 10))
    shots = [s for s in shots if not s.startswith("gap=")]
    files = P.image_list(rsproj)
    clicks = []
    for l in Path(cp_csv).read_text(encoding="utf-8").splitlines():
        q = [v.strip() for v in l.split(",")]
        if len(q) >= 4:
            clicks.append((Path(q[0]).name.lower(), q[1], float(q[2]), float(q[3])))
    doc = Metashape.Document()
    doc.open(str(Path(psx).resolve()))
    for shot in shots:
        old = [c for c in doc.chunks if c.label.split(" ")[0] == shot]
        fr = sorted((int(p.stem[-4:]), p) for p in files if re.fullmatch(re.escape(shot) + r"_\d{4}", p.stem))
        pieces, cur = [], [fr[0]]
        for a, b in zip(fr, fr[1:]):
            if b[0] - a[0] > gap:
                pieces.append(cur); cur = []
            cur.append(b)
        pieces.append(cur)
        for piece in pieces:
            if len(piece) < 2:
                continue
            chunk = doc.addChunk()
            chunk.label = f"{shot}#{piece[0][0]}-{piece[-1][0]}"
            chunk.crs = Metashape.CoordinateSystem(P.LOCAL)
            chunk.marker_crs = Metashape.CoordinateSystem(P.LOCAL)
            chunk.addPhotos([str(p) for _, p in piece], load_reference=False)
            s = chunk.cameras[0].sensor
            for c in chunk.cameras:
                c.sensor = s
                c.reference.enabled = False
            for x in list(chunk.sensors):
                if x != s:
                    chunk.remove([x])
            s.label = chunk.label
            s.fixed_params = ["K2", "K3", "K4", "P1", "P2", "B1", "B2"]
            for d, cams in P.groupby_dir([c for c in chunk.cameras if Path(c.photo.path + ".mask.png").exists()]).items():
                chunk.generateMasks(path=str(d / "{filename}.jpg.mask.png"), masking_mode=Metashape.MaskingModeFile,
                                    cameras=cams)
            P.add_markers(chunk, gcp_csv, clicks)
            base = chunk.label
            try:
                chunk.matchPhotos(downscale=1, generic_preselection=True, reference_preselection=False,
                                  filter_mask=True, mask_tiepoints=False, filter_stationary_points=True,
                                  keypoint_limit=60000, tiepoint_limit=10000, keep_keypoints=True, guided_matching=True)
                chunk.alignCameras(adaptive_fitting=False)
            except Exception as e:
                print(f"[split] {base}: {e}", flush=True)
            ok = sum(c.transform is not None for c in chunk.cameras)
            if ok < 2:
                chunk.label = base + " NOT ALIGNED"
            elif len(P.placed_markers(chunk)) < 3:
                chunk.label = base + " FEW MARKERS"
            else:
                chunk.updateTransform(); P.optimize(chunk)
                f = Metashape.TiePoints.Filter()
                f.init(chunk, criterion=Metashape.TiePoints.Filter.ReprojectionError)
                f.removePoints(1.0)
                chunk.updateTransform(); P.optimize(chunk)
                chunk.label = base + " OK"
            print(f"[split] {chunk.label}: {ok}/{len(chunk.cameras)} frames", flush=True)
        doc.remove(old)
        doc.save()
    P.report(psx, doc)


if __name__ == "__main__":
    main(*sys.argv[1:])
