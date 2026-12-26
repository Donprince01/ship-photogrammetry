"""One overview of all masked reference photos (photo_* shots), numbered, for a wrong-vessel check.

    python tools_photo_sheet.py

Writes data/contact_sheets/_photos_overview.jpg and prints the number -> shot name list.
"""
import json

import cv2
import numpy as np

import config


def main():
    manifest = json.loads(config.MANIFEST.read_text(encoding="utf-8"))
    shots = [s for s in manifest if s.startswith("photo_")]
    tiles = []
    for i, shot in enumerate(shots):
        frame = manifest[shot][0]
        img = cv2.imread(str(config.FRAME_DIR / shot / frame))
        mask = cv2.imread(str(config.MASK_DIR / shot / f"{frame.rsplit('.', 1)[0]}_mask.png"), 0)
        if img is None or mask is None:
            continue
        t = img.copy()
        t[mask == 0] = (t[mask == 0] * 0.3).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(t, cnts, -1, (0, 255, 255), max(2, img.shape[0] // 250))
        t = cv2.resize(t, (360, int(360 * img.shape[0] / img.shape[1])))
        t = cv2.copyMakeBorder(t, 0, max(0, 240 - t.shape[0]), 0, 0, cv2.BORDER_CONSTANT)[:240]
        cv2.putText(t, str(i), (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        tiles.append(t)
        print(i, shot)
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles), 8)])
    out = config.SHEET_DIR / "_photos_overview.jpg"
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("Overview:", out)


if __name__ == "__main__":
    main()
