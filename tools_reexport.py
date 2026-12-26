"""Recompute scale/orientation for an existing alignment without rerunning COLMAP.

    python tools_reexport.py <work> [<shot> ...]

Reads <work>/source/sparse/0 (COLMAP text model) and writes a fresh export to
<work>/export_v2 (report JSON, tie-point PLY). The original export is kept.
"""
import shutil
import sys
from pathlib import Path

import step4_colmap as sc


def main(work, shots):
    work = Path(work).absolute()
    model = work / "source" / "sparse" / "0"
    records = [r for r in sc.inputs() if not shots or r[0].parts[0] in shots]
    tmp = work / "_reexport"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    sc.export_alignment(tmp, records, [(model, sc.read_model(model))])
    dest = work / "export_v2"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(tmp / "export"), str(dest))
    tmp.rmdir()
    print("Re-export:", dest)


if __name__ == "__main__":
    main(sys.argv[1], set(sys.argv[2:]))
