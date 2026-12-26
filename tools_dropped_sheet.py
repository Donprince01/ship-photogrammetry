"""Overview of shots that are NOT in the manifest (dropped by masking or rejected), numbered.

    python tools_dropped_sheet.py [video-id-filter]

Shows the middle frame of every extracted shot folder that is missing from
data/manifest.json or listed in REJECT_SHOTS, so deck/helideck footage that was
lost before reconstruction is easy to spot. Writes data/contact_sheets/_dropped_overview.jpg.
"""
import json
import sys

import cv2
import numpy as np

import config


def main(filt=""):
    manifest = json.loads(config.MANIFEST.read_text(encoding="utf-8"))
    shots = [d for d in sorted(config.FRAME_DIR.iterdir()) if d.is_dir() and filt in d.name
             and not d.name.startswith("photo_")
             and (d.name not in manifest or d.name in config.REJECT_SHOTS)]
    tiles = []
    for i, d in enumerate(shots):
        frames = sorted(d.glob("*.jpg"))
        img = cv2.imread(str(frames[len(frames) // 2]))
        t = cv2.resize(img, (320, 180))
        label = f"{i} {d.name[-16:]} ({len(frames)})"
        cv2.rectangle(t, (0, 0), (320, 22), (0, 0, 0), -1)
        cv2.putText(t, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(t)
        print(i, d.name, len(frames), "REJECTED" if d.name in config.REJECT_SHOTS else "dropped by masking")
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles), 8)])
    out = config.SHEET_DIR / "_dropped_overview.jpg"
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("Overview:", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
