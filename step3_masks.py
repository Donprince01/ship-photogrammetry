"""Step 3: find the ship in every frame and write a mask for it.

YOLO finds boats, SAM 2 cuts out the exact outline. Within a shot the same
boat is followed from frame to frame (box overlap), so another vessel in the
picture (a ferry, a tug) is not picked up halfway through. Frames where no
ship of sufficient size is found are dropped. Masks are cleaned (main region
only, holes filled) and people are cut out, since crew and crowds move.

Output (in the data set folder, config.DATA_DIR):
  masks/<shot>/<frame>_mask.png   white = ship, black = ignore
  contact_sheets/<shot>.jpg       quick visual check per shot
  manifest.json                   which frames survived, per shot
"""
import json

import cv2
import numpy as np
from ultralytics import SAM, YOLO

import config

BOAT = 8    # COCO class id for "boat"
PERSON = 0  # COCO class id for "person"


def clean_mask(mask, keep_ratio=0.2):
    """Keep the main ship region(s) and fill holes.

    SAM sometimes returns speckle on water/sky and holes in the hull (people,
    railings). Keep connected regions of at least keep_ratio x the largest one,
    then fill interior holes, so a deck seen from above becomes one solid region.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero(areas >= keep_ratio * areas.max())
    solid = np.isin(labels, keep).astype(np.uint8) * 255
    contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(solid)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def people_mask(det, shape, grow=15):
    """Union of YOLO person masks (dilated): crew and crowds move between frames."""
    out = np.zeros(shape, np.uint8)
    if det.masks is None or det.boxes is None:
        return out
    cls = det.boxes.cls.cpu().numpy().astype(int)
    for m, c in zip(det.masks.data.cpu().numpy(), cls):
        if c == PERSON:
            m = cv2.resize((m > 0.5).astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
            out |= m * 255
    return cv2.dilate(out, np.ones((grow, grow), np.uint8)) if out.any() else out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def pick_box(boxes, prev):
    if not len(boxes):
        return None
    if prev is not None:
        scores = [iou(b, prev) for b in boxes]
        i = int(np.argmax(scores))
        if scores[i] > 0.1:
            return boxes[i]
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    return boxes[int(np.argmax(areas))]


def contact_sheet(items, out):
    if not items:
        return
    items = items[:: max(1, len(items) // 12)][:12]
    thumbs = []
    for img, mask in items:
        t = img.copy()
        t[mask == 0] = (t[mask == 0] * 0.3).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(t, cnts, -1, (0, 255, 255), max(2, img.shape[0] // 300))
        thumbs.append(cv2.resize(t, (480, int(480 * img.shape[0] / img.shape[1]))))
    h = max(t.shape[0] for t in thumbs)
    thumbs = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in thumbs]
    while len(thumbs) % 4:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[i:i + 4]) for i in range(0, len(thumbs), 4)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    yolo = YOLO(config.YOLO_MODEL)
    sam = SAM(config.SAM_MODEL)
    config.MASK_DIR.mkdir(parents=True, exist_ok=True)
    config.SHEET_DIR.mkdir(parents=True, exist_ok=True)
    kernel = np.ones((2 * config.MASK_DILATE_PX + 1,) * 2, np.uint8)
    manifest = {}

    for shot in sorted(p for p in config.FRAME_DIR.iterdir() if p.is_dir()):
        if shot.name in config.REJECT_SHOTS:
            continue
        out_dir = config.MASK_DIR / shot.name
        out_dir.mkdir(exist_ok=True)
        done = out_dir / "_done.json"
        if done.exists():                       # resume: shot already processed
            kept = json.loads(done.read_text())
            if len(kept) >= 2 or (shot.name.startswith("photo_") and kept):
                manifest[shot.name] = kept
            continue
        prev, kept, sheet = None, [], []
        for f in sorted(shot.glob("*")):
            img = cv2.imread(str(f))
            if img is None:
                continue
            det = yolo(img, classes=[BOAT, PERSON], conf=0.25, verbose=False)[0]
            boxes = []
            if det.boxes is not None:
                cls = det.boxes.cls.cpu().numpy().astype(int)
                boxes = det.boxes.xyxy.cpu().numpy()[cls == BOAT]
            box = pick_box(boxes, prev)
            if box is None:
                prev = None
                continue
            res = sam(img, bboxes=[box.tolist()], verbose=False)[0]
            if res.masks is None or len(res.masks.data) == 0:
                continue
            mask = (res.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
            if mask.shape != img.shape[:2]:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            mask = clean_mask(mask)
            if (mask > 0).mean() < config.MIN_SHIP_AREA:
                continue
            mask = cv2.dilate(mask, kernel)
            mask[people_mask(det, mask.shape) > 0] = 0   # people last, so they stay cut out
            cv2.imwrite(str(out_dir / f"{f.stem}_mask.png"), mask)
            kept.append(f.name)
            sheet.append((img, mask))
            prev = box
        done.write_text(json.dumps(kept))
        if len(kept) >= 2 or (shot.name.startswith("photo_") and kept):
            manifest[shot.name] = kept
            contact_sheet(sheet, config.SHEET_DIR / f"{shot.name}.jpg")
        print(f"[{'ok' if shot.name in manifest else 'drop'}] {shot.name}: {len(kept)} frames with ship")

    config.MANIFEST.write_text(json.dumps(manifest, indent=1))
    print(f"\n{len(manifest)} shots, {sum(map(len, manifest.values()))} frames -> {config.MANIFEST}")
    print("Check data/contact_sheets; put bad shot names in config.REJECT_SHOTS and rerun if needed.")


if __name__ == "__main__":
    main()
