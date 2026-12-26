"""Chunks of the per-shot project that are aligned (" OK") but fit the Rhino points badly (median marker
3D error above a limit) are placed again frame by frame from their clicks (PnP), then everything is merged.

    python tools_ms_refit_bad.py <project.psx> [limit_mm=500]
"""
import sys
from pathlib import Path

import Metashape

import tools_ms_merge as MG
import tools_ms_pershot as P
import tools_ms_pnp as PN


def main(psx, limit=500):
    limit = float(limit)
    doc = Metashape.Document()
    doc.open(str(Path(psx).resolve()), read_only=True)
    bad = []
    for ch in doc.chunks:
        if not ch.label.endswith(" OK"):
            continue
        e = sorted(r[1].norm() * 1000 for r in P.marker_errors(ch) if r[1] is not None)
        if e and e[len(e) // 2] > limit:
            bad.append(ch.label.split(" ")[0])
            print(f"[refit] {ch.label}: median {e[len(e) // 2]:.0f} mm -> PnP per frame", flush=True)
    del doc
    if bad:
        PN.main(str(Path(psx).resolve()), *bad)
    MG.main(str(Path(psx).resolve()))


if __name__ == "__main__":
    if not Metashape.app.activated:
        sys.exit("Metashape Pro is not activated")
    main(*sys.argv[1:])
