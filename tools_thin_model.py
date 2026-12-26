"""Make a thinned copy of an alignment for the dense step: every Nth frame per shot.

    python tools_thin_model.py <align-work> <out-source> [N]

Neighbouring video frames are nearly identical, so dense reconstruction on
every 3rd frame gives practically the same coverage at a third of the cost.
<out-source> gets images/ and masks/ as junctions to the original source and
sparse/0 as the reduced COLMAP text model; pass it to step4_hybrid.py prepare.
"""
import subprocess
import sys
from pathlib import Path

import config
from step4_colmap import executable, run
from step4_hybrid import image_cameras


def main(work, out, every=3):
    work, out = Path(work).absolute(), Path(out).absolute()
    model = work / "source" / "sparse" / "0"
    names = sorted(image_cameras(model))
    by_shot = {}
    for n in names:
        by_shot.setdefault(n.parts[0], []).append(n)
    drop = [n for frames in by_shot.values() for i, n in enumerate(frames) if i % every]
    out.mkdir(parents=True)
    for sub in ("images", "masks"):
        subprocess.run(["cmd", "/c", "mklink", "/J", str(out / sub), str(work / "source" / sub)],
                       check=True, capture_output=True)
    lst = out / "drop.txt"
    lst.write_text("".join(n.as_posix() + "\n" for n in drop), encoding="utf-8")
    colmap = executable("colmap", config.TOOLS_DIR / "colmap-4.2.1/bin")
    reduced = out / "_reduced_bin"
    reduced.mkdir()
    run(colmap, "image_deleter", "--input_path", model, "--output_path", reduced,
        "--image_names_path", lst)
    text = out / "sparse" / "0"
    text.mkdir(parents=True)
    run(colmap, "model_converter", "--input_path", reduced, "--output_path", text, "--output_type", "TXT")
    print(f"Kept {len(names) - len(drop)} of {len(names)} frames -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3)
