"""v13: like v12, but texture only with the placed frames that line up with v7.

    python tools_v13.py <max_shift_px> <min_corr>

Reads gcp_curate2/frame_score.csv (tools_frame_score.py), keeps the frames whose v7
render lines up within max_shift_px (at 1920 wide) and correlates at least min_corr,
then builds gcp_curate3 the same way the overnight run built v12 (v7 cameras + kept
frames, locked; align only; retexture v7's shape), compares v7 / v12 / v13 and places
v13 in Rhino on a new layer.
"""
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
W = ROOT / "work-rs-data2"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")


def run(*args, log):
    with open(log, "a", encoding="utf-8", errors="replace") as f:
        return subprocess.run([PY, "-u", *map(str, args)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode


def main(max_shift, min_corr):
    max_shift, min_corr = float(max_shift), float(min_corr)
    keep = []
    for r in csv.DictReader(open(W / "gcp_curate2" / "frame_score.csv", encoding="utf-8")):
        try:
            if float(r["shift_px1920"]) <= max_shift and float(r["corr_ecc"]) >= min_corr:
                keep.append(r["frame"])
        except ValueError:
            pass
    print(f"keeping {len(keep)} frames")
    src_img, src_pri = W / "input" / "curate2", W / "gcp_curate2" / "priors"
    dst, pri, g3 = W / "input" / "curate3", W / "gcp_curate3" / "priors", W / "gcp_curate3"
    for d in (dst, pri):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    for x in (W / "gcp_grow" / "priors").glob("*.xmp"):
        shutil.copy(x, pri / x.name)
    for s in keep:
        shutil.copy(src_img / f"{s}.jpg", dst / f"{s}.jpg")
        m = src_img / f"{s}.jpg.mask.png"
        if m.exists():
            shutil.copy(m, dst / m.name)
        shutil.copy(src_pri / f"{s}.xmp", pri / f"{s}.xmp")
    (g3 / "frames.txt").write_text("\n".join(sorted(keep)) + "\n", encoding="utf-8")
    log = g3 / "build_log.txt"
    run("tools_rs_gcp_run.py", "work-rs-data2/gcp_curate3/run1", "work-rs-data2/gcp_deckcam", "0.1",
        "kzPVXWsR3RA_s000", "pohjantahden_full_s012", "pohjantahden_full_s052", "pohjantahden_full_s563", "curate3",
        "priors=work-rs-data2/gcp_curate3/priors", "lock=all", "align_only", log=log)
    run("tools_rs_retexture.py", "work-rs-data2/gcp_curate3/run1/turva.rsproj", "work-rs-data2/gcp_deckcam/run1/flatdeck_m.obj",
        "work-rs-data2/gcp_curate3/run1/retex", "turva_curate3_v13", "work-rs-data2/gcp_curate3/turva_curate3.rsproj", log=log)
    v13 = g3 / "run1" / "retex" / "turva_curate3_v13_mm.obj"
    if not v13.exists():
        print("v13 was not made; see gcp_curate3/build_log.txt")
        return 1

    sys.path.insert(0, str(ROOT))
    from tools_deck_check import read_textured
    from tools_render_match import render
    from tools_sil_shot import look_at
    meshes = {"v7": W / "gcp_deckcam/run1/retex/turva_deckcam_v7_mm.obj",
              "v12": W / "gcp_curate2/run1/retex/turva_curate2_v12_mm.obj", "v13": v13}
    views = {"port": (50, 160, 25), "stbd": (50, -160, 25), "bow": (190, -40, 35), "stern": (-90, 30, 30),
             "port_close": (40, 60, 12)}
    w, h = 900, 500
    rows = []
    loaded = {}
    for name, o in meshes.items():
        V, T, F = read_textured(str(o))
        loaded[name] = (V / 1000, T, F, cv2.imread(str(o).replace("_mm.obj", "_diffuse.png")))
    for vn, cam in views.items():
        row = []
        for name, (V, T, F, tex) in loaded.items():
            C = np.array(cam, float)
            img, ids = render(V, T, F, tex, look_at(C, np.array([50.0, 0, 8])), C, 50 / 36 * w, w, h)
            img[ids < 0] = 255
            cv2.putText(img, f"{name} {vn}", (10, 30), 0, 0.8, (0, 0, 255), 2)
            row.append(img)
        rows.append(np.hstack(row))
    cv2.imwrite(str(g3 / "cmp_v7_v12_v13.png"), np.vstack(rows))
    print("comparison -> gcp_curate3/cmp_v7_v12_v13.png")
    return run("tools_rhino_pieces.py", "place", str(v13), "RealityScan v13 (v7 shape, best-lined-up frames)", log=log)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
