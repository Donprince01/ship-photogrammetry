"""Numbered overview of the shots kept in the manifest (middle frame + mask outline).

    python tools_kept_sheet.py <shot-name-filter>     e.g. pohjantahden_full, photo_, "" (all)

Writes <data set>/contact_sheets/_kept_<filter>.jpg and prints number -> shot name,
for a quick wrong-vessel / bad-mask check before reconstruction.
"""
import json
import sys

import cv2
import numpy as np

import config


def main(filt=""):
    manifest = json.loads(config.MANIFEST.read_text(encoding="utf-8"))
    shots = [s for s in manifest if filt in s and s not in config.REJECT_SHOTS]
    tiles = []
    for i, shot in enumerate(shots):
        frames = manifest[shot]
        frame = frames[len(frames) // 2]
        # imdecode(fromfile) instead of imread: works with non-ASCII paths on Windows
        read = lambda p, flag: cv2.imdecode(np.fromfile(str(p), np.uint8), flag) if p.is_file() else None
        img = read(config.FRAME_DIR / shot / frame, cv2.IMREAD_COLOR)
        mask = read(config.MASK_DIR / shot / f"{frame.rsplit('.', 1)[0]}_mask.png", cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            continue
        t = img.copy()
        t[mask == 0] = (t[mask == 0] * 0.3).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(t, cnts, -1, (0, 255, 255), max(2, img.shape[0] // 250))
        t = cv2.resize(t, (320, int(320 * img.shape[0] / img.shape[1])))
        t = cv2.copyMakeBorder(t, 0, max(0, 200 - t.shape[0]), 0, 0, cv2.BORDER_CONSTANT)[:200]
        cv2.rectangle(t, (0, 0), (320, 22), (0, 0, 0), -1)
        cv2.putText(t, f"{i} {shot[-18:]} ({len(frames)})", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(t)
        print(i, shot, len(frames))
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles), 8)])
    out = config.SHEET_DIR / f"_kept_{filt or 'all'}.jpg"
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("Overview:", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
