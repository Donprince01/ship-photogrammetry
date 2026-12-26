"""Place cameras one by one from their clicks (PnP), for images that cannot be aligned by matching:
single photos and video stretches filmed from one spot (pan / zoom without parallax).

    python tools_ms_pnp.py <project.psx> <chunk-label-prefix> [<chunk-label-prefix> ...] [min=6]

For every camera in the named chunks with >= min clicked markers that have reference positions: pinhole,
principal point centred, focal length searched (tools_pnp_priors.solve), RANSAC. Accepted when the median
click error is <= 0.6 % of the image width (about 7 px at 1280). The camera gets its own sensor with the
solved focal length (fixed) and its pose; the chunk transform is set to identity so the chunk is in the
Rhino frame (metres). The chunk label gets the suffix " PNP n/m". Writes a short report.
"""
import sys
from pathlib import Path

import cv2
import Metashape
import numpy as np

import tools_pnp_priors as PP


def main(psx, *labels):
    mn = int(next((s.split("=")[1] for s in labels if s.startswith("min=")), 6))
    labels = [s for s in labels if not s.startswith("min=")]
    doc = Metashape.Document()
    doc.open(str(Path(psx).resolve()))
    for chunk in doc.chunks:
        if not any(chunk.label.startswith(l) for l in labels):
            continue
        base = chunk.label.split(" ")[0]
        chunk.transform.matrix = Metashape.Matrix.Diag([1, 1, 1, 1])
        placed = 0
        for c in chunk.cameras:
            c.transform = None
            rows = []
            for m in chunk.markers:
                pr = m.projections[c] if c in m.projections.keys() else None
                if pr is None or not m.reference.enabled or max(m.reference.accuracy) > 1:
                    continue
                L = m.reference.location
                rows.append(((L.x, L.y, L.z), pr.coord[0], pr.coord[1]))
            if len(rows) < mn:
                continue
            w, h = c.photo.image().width, c.photo.image().height
            best = PP.solve(rows, w, h)
            if best is not None and best[1] >= 190:      # focal at the search limit: zoom and distance not pinned down
                print(f"[pnp] {Path(c.photo.path).name}: {len(rows)} clicks, focal at the limit - not placed", flush=True)
                continue
            if best is None or best[0] > 0.006 * w:
                print(f"[pnp] {Path(c.photo.path).name}: {len(rows)} clicks, no good solution"
                      + ("" if best is None else f" (median {best[0]:.1f} px)"), flush=True)
                continue
            err, f35, rv, tv = best
            R, _ = cv2.Rodrigues(rv)
            C = -R.T @ tv.reshape(3)
            s = chunk.addSensor()
            s.label = Path(c.photo.path).stem
            s.type = Metashape.Sensor.Type.Frame
            s.width, s.height = w, h
            cal = Metashape.Calibration()
            cal.width, cal.height = w, h
            cal.f = f35 / 36 * max(w, h)
            s.user_calib = cal
            s.fixed = True
            c.sensor = s
            Rw = R.T
            c.transform = Metashape.Matrix([[Rw[0, 0], Rw[0, 1], Rw[0, 2], C[0]],
                                            [Rw[1, 0], Rw[1, 1], Rw[1, 2], C[1]],
                                            [Rw[2, 0], Rw[2, 1], Rw[2, 2], C[2]],
                                            [0, 0, 0, 1]])
            placed += 1
            print(f"[pnp] {Path(c.photo.path).name}: {len(rows)} clicks, median {err:.1f} px, f35 {f35:.0f} mm", flush=True)
        for s in list(chunk.sensors):
            if not any(c.sensor == s for c in chunk.cameras):
                chunk.remove([s])
        chunk.label = f"{base} PNP {placed}/{len(chunk.cameras)}"
        print(f"[pnp] {chunk.label}", flush=True)
        doc.save()


if __name__ == "__main__":
    main(*sys.argv[1:])
