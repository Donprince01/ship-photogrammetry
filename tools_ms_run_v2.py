"""One Metashape per-video run from the points-tool clicks (build, align, split, PnP, merge).

    python tools_ms_run_v2.py <out.psx> <image-folder> <clicks.csv> <gcp.csv> [<shot-to-split> ...]

Images: every jpg under <image-folder> (by_angle), minus _doubles / unplaced / DO NOT USE.
Chunks that do not align on their own (FEW MARKERS, NOT ALIGNED) and the "singles" are placed per photo by PnP.
"""
import sys
from pathlib import Path

import Metashape

import tools_ms_merge as MG
import tools_ms_pershot as P
import tools_ms_pnp as PN
import tools_ms_split as SP


def main(psx, folder, clicks, gcp, *split):
    psx = Path(psx).resolve()
    psx.parent.mkdir(parents=True, exist_ok=True)
    P.build(psx, folder, clicks, gcp)
    P.align(psx)
    if split:
        SP.main(str(psx), folder, clicks, gcp, *split)
    doc = Metashape.Document()
    doc.open(str(psx), read_only=True)
    todo = sorted({c.label.split(" ")[0] for c in doc.chunks if not c.label.endswith(" OK")})
    del doc
    print("[run] PnP for:", ", ".join(todo), flush=True)
    if todo:
        PN.main(str(psx), *todo)
    MG.main(str(psx))


if __name__ == "__main__":
    if not Metashape.app.activated:
        sys.exit("Metashape Pro is not activated")
    main(*sys.argv[1:])
