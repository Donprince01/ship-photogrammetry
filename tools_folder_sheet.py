"""Numbered contact sheet of all images in a folder (for reviewing reference material).

    python tools_folder_sheet.py <folder> <out.jpg> [columns]

Prints number -> file name and pixel size, writes one overview image.
"""
import sys
from pathlib import Path

import cv2
import numpy as np


def main(folder, out, cols=12):
    files = sorted(p for p in Path(folder).iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff"))
    tiles = []
    for i, f in enumerate(files):
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        t = cv2.resize(img, (240, int(240 * h / w)))
        t = cv2.copyMakeBorder(t, 0, max(0, 170 - t.shape[0]), 0, 0, cv2.BORDER_CONSTANT)[:170]
        cv2.rectangle(t, (0, 0), (240, 18), (0, 0, 0), -1)
        cv2.putText(t, f"{i} {w}x{h}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        tiles.append(t)
        print(i, f.name, f"{w}x{h}")
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("Overview:", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 12)
