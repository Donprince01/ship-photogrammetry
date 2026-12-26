"""Add single reference photos: copy as JPG into the input folders and make a ship mask.

    python tools_add_photos.py <name>=<image file> [...]

Each photo becomes work-rs-data2/input/photo_<name>/<name>.jpg with <name>.jpg.mask.png
(YOLO finds the boat, SAM 2 cuts its outline, people are cut out; step3_masks.py).
When no boat is found (e.g. a view from on board) no mask is written: matching then
uses the whole picture.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM, YOLO

import config
from step3_masks import BOAT, PERSON, clean_mask, people_mask

WORK = Path(__file__).parent / "work-rs-data2"


def main(*items):
    yolo, sam = YOLO(config.YOLO_MODEL), SAM(config.SAM_MODEL)
    kernel = np.ones((2 * config.MASK_DILATE_PX + 1,) * 2, np.uint8)
    for it in items:
        name, src = it.split("=", 1)
        img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
        d = WORK / "input" / f"photo_{name}"
        d.mkdir(parents=True, exist_ok=True)
        jpg = d / f"{name}.jpg"
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(jpg))
        det = yolo(img, classes=[BOAT, PERSON], conf=0.25, verbose=False)[0]
        boxes = []
        if det.boxes is not None:
            cls = det.boxes.cls.cpu().numpy().astype(int)
            boxes = det.boxes.xyxy.cpu().numpy()[cls == BOAT]
        if not len(boxes):
            print(f"{name}: {img.shape[1]}x{img.shape[0]}, no ship found, no mask")
            continue
        box = boxes[np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))]
        res = sam(img, bboxes=[box.tolist()], verbose=False)[0]
        mask = (res.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = cv2.dilate(clean_mask(mask), kernel)
        mask[people_mask(det, mask.shape) > 0] = 0
        cv2.imencode(".png", mask)[1].tofile(str(jpg) + ".mask.png")
        print(f"{name}: {img.shape[1]}x{img.shape[0]}, ship mask {(mask > 0).mean():.0%} of the picture")


if __name__ == "__main__":
    main(*sys.argv[1:])
