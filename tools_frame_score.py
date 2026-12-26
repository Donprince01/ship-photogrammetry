"""Score placed frames: how well does v7, drawn with the frame's camera, line up with the frame?

    python tools_frame_score.py <frames.txt> <priors-dir> <images-dir> <out.csv>

v7 is rendered with each camera (960 px wide), and the frame and render are compared on
edge images inside the rendered ship: correlation as placed, and the shift (ECC
translation, in px at 1920 wide) that lines them up best. A frame whose camera is a few
pixels off still looks fine but smears the texture where it is blended.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from tools_auto_cp import imread_u
from tools_deck_check import read_textured
from tools_gcp_from_hull import read_cam
from tools_render_match import render

ROOT = Path(__file__).parent
V7 = ROOT / "work-rs-data2/gcp_deckcam/run1/retex/turva_deckcam_v7_mm.obj"


def edges(g):
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.2)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return m / (m.mean() + 1e-6)


def main(frames, priors, images, out_csv):
    V, T, F = read_textured(str(V7))
    V = V / 1000
    tex = cv2.imread(str(V7).replace("_mm.obj", "_diffuse.png"))
    rows = []
    for stem in Path(frames).read_text(encoding="utf-8").split():
        cam = read_cam(Path(priors) / f"{stem}.xmp")
        if cam is None or cam["f"] * 36 > 150 or np.abs(cam["C"]).max() > 1000:     # not aligned / blown up
            rows.append([stem, "", "", "", "lost"])
            continue
        I = imread_u(Path(images) / f"{stem}.jpg")
        H0, W0 = I.shape[:2]
        w = 960
        h = int(round(H0 * w / W0))
        I = cv2.resize(I, (w, h), interpolation=cv2.INTER_AREA)
        img, ids = render(V, T, F, tex, cam["R"], cam["C"], cam["f"] * max(w, h), w, h)
        m = ids >= 0
        cover = m.mean()
        if m.sum() < 2000:
            rows.append([stem, f"{cover:.3f}", "", "", ""])
            continue
        a = edges(cv2.cvtColor(I, cv2.COLOR_BGR2GRAY))
        b = edges(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        mk = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8))
        c0 = float(np.corrcoef(a[mk > 0], b[mk > 0])[0, 1])
        Wm = np.eye(2, 3, dtype=np.float32)
        try:
            c1, Wm = cv2.findTransformECC(b, a, Wm, cv2.MOTION_TRANSLATION,
                                          (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4), mk, 5)
            shift = float(np.hypot(*Wm[:, 2])) * 1920 / w
        except cv2.error:
            c1, shift = np.nan, np.nan
        rows.append([stem, f"{cover:.3f}", f"{c0:.3f}", f"{c1:.3f}", f"{shift:.1f}"])
        print(*rows[-1], flush=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["frame", "cover", "corr", "corr_ecc", "shift_px1920"]] + rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
