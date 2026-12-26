"""Ship masks for single photos, written next to each photo as <photo>.mask.png (points tool / by_angle style).

    python tools_photo_masks.py <photo> [<photo> ...] [--sheet out.jpg] [--points]

YOLO finds the boats and SAM 2 cuts out the largest one (the Turva in our press photos); people are removed.
With --points, or when YOLO finds no boat (on-board views), SAM is seeded with points in the lower middle.
An existing mask is never overwritten.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import config
from step3_masks import clean_mask, people_mask, BOAT, PERSON


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("--sheet", type=Path)
    ap.add_argument("--points", action="store_true")
    o = ap.parse_args()
    from ultralytics import SAM, YOLO
    yolo, sam = YOLO(config.YOLO_MODEL), SAM(config.SAM_MODEL)
    kernel = np.ones((2 * config.MASK_DILATE_PX + 1,) * 2, np.uint8)
    tiles = []
    for p in o.photos:
        out = p.with_name(p.name + ".mask.png")
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        det = yolo(img, classes=[BOAT, PERSON], conf=0.25, verbose=False)[0]
        boxes = []
        if det.boxes is not None:
            cls = det.boxes.cls.cpu().numpy().astype(int)
            boxes = det.boxes.xyxy.cpu().numpy()[cls == BOAT]
        if len(boxes) and not o.points:
            bx = boxes[np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))]
            res = sam(img, bboxes=[bx.tolist()], verbose=False)[0]; how = "box"
        else:
            pts = [[w * 0.5, h * 0.6], [w * 0.4, h * 0.75], [w * 0.6, h * 0.75]]
            res = sam(img, points=[pts], labels=[[1, 1, 1]], verbose=False)[0]; how = "points"
        if res.masks is None or len(res.masks.data) == 0:
            print(p.name, "no mask"); continue
        m = (res.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        m = clean_mask(m)
        m = cv2.dilate(m, kernel); m[people_mask(det, m.shape) > 0] = 0
        if out.exists():
            print(p.name, "mask exists, kept")
        else:
            cv2.imencode(".png", m)[1].tofile(str(out))
            print(p.name, how, f"{(m > 0).mean():.3f} of the frame")
        vis = img.copy(); vis[m == 0] = (vis[m == 0] * 0.3).astype(np.uint8)
        t = cv2.resize(vis, (480, int(480 * h / w))); t = cv2.copyMakeBorder(t, 0, max(0, 360 - t.shape[0]), 0, 0, 0)[:360]
        cv2.putText(t, f"{len(tiles)} {how}", (5, 22), 0, 0.7, (0, 255, 255), 2); tiles.append(t)
    if o.sheet and tiles:
        while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(o.sheet), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


if __name__ == "__main__":
    main()
