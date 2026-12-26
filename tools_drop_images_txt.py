"""Remove images from a COLMAP text model (cameras/images/points3D.txt) in place.

    python tools_drop_images_txt.py <model-dir> <names.txt>

Drops the listed images, their observations in points3D (points left with fewer
than 2 observations are removed) and cameras no image uses any more. Used to
take degenerate cameras (focal length > 20x image width) out before RealityScan
-loadColmap, which otherwise runs out of memory.
"""
import sys
from pathlib import Path


def main(model, names_file):
    model = Path(model)
    drop = {n.strip().replace("\\", "/") for n in Path(names_file).read_text(encoding="utf-8").splitlines() if n.strip()}
    lines = (model / "images.txt").read_text(encoding="utf-8").splitlines()
    header = [l for l in lines if l.startswith("#")]
    body = [l for l in lines if not l.startswith("#")]
    kept, dropped_ids, used_cams = [], set(), set()
    for i in range(0, len(body) - 1, 2):
        pose, pts = body[i], body[i + 1]
        f = pose.split(maxsplit=9)
        if f[9].strip().replace("\\", "/") in drop:
            dropped_ids.add(f[0])
        else:
            kept += [pose, pts]
            used_cams.add(f[8])
    (model / "images.txt").write_text("\n".join(header + kept) + "\n", encoding="utf-8")

    out, removed_pts = [], 0
    for l in (model / "points3D.txt").read_text(encoding="utf-8").splitlines():
        if l.startswith("#") or not l.strip():
            out.append(l)
            continue
        f = l.split()
        track = [(f[k], f[k + 1]) for k in range(8, len(f), 2) if f[k] not in dropped_ids]
        if len(track) < 2:
            removed_pts += 1
            continue
        out.append(" ".join(f[:8] + [x for t in track for x in t]))
    (model / "points3D.txt").write_text("\n".join(out) + "\n", encoding="utf-8")

    cams = [l for l in (model / "cameras.txt").read_text(encoding="utf-8").splitlines()
            if l.startswith("#") or (l.strip() and l.split()[0] in used_cams)]
    (model / "cameras.txt").write_text("\n".join(cams) + "\n", encoding="utf-8")
    print(f"dropped {len(dropped_ids)} images, {removed_pts} points; {len(kept) // 2} images left")


if __name__ == "__main__":
    main(*sys.argv[1:])
