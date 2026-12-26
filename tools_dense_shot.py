"""Extract one shot of a video more densely than step2 did, with ship masks.

    python tools_dense_shot.py <video-id> <shot-index> <every_s> <out-name>

Shots are cut the same way as step2_frames.py (histogram correlation below
SCENE_CUT_CORR; shots shorter than MIN_SHOT_S are skipped, so shot indices match).
In the chosen shot the sharpest frame of every <every_s> window is kept (no 150-frame
cap), near-duplicates dropped (MIN_CHANGE). Each frame gets a YOLO + SAM ship mask
(people cut out) as in step3_masks.py; frames without a ship are skipped.
Writes work-rs-data2/input/<out-name>/<out-name>_NNNN.jpg + .jpg.mask.png.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

import config
from step2_frames import grey720, hist, sharpness
from step3_masks import BOAT, PERSON, clean_mask, people_mask, pick_box

WORK = Path(__file__).parent / "work-rs-data2"


def shot_span(path, index):
    """(start_s, end_s) of shot <index>, counting shots like step2 does."""
    cap = cv2.VideoCapture(str(path))
    prev, start, spans = None, 0.0, []
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        ok, frame = cap.retrieve()
        h = hist(frame)
        if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_CORREL) < config.SCENE_CUT_CORR:
            if t - start >= config.MIN_SHOT_S:
                spans.append((start, t))
                if len(spans) > index:
                    break
            start = t
        prev = h
    else:
        pass
    if len(spans) <= index:
        spans.append((start, 1e9))
    cap.release()
    return spans[index]


def main(vid, index, every_s, name):
    index, every_s = int(index), float(every_s)
    video = next((config.VIDEO_DIR).glob(f"{vid}.*"))
    t0, t1 = shot_span(video, index)
    print(f"shot {index}: {t0:.1f}-{t1:.1f} s", flush=True)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    window = max(1, int(round(fps * every_s)))
    cands, best, k = [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t >= t1 - 0.05:
            break
        g = grey720(frame)
        s = sharpness(g)
        if best is None or s > best[0]:
            best = (s, frame, g)
        k += 1
        if k % window == 0:
            cands.append(best)
            best = None
    cap.release()
    keep, last = [], None
    for s, frame, g in cands:
        if s < config.MIN_SHARPNESS:
            continue
        small = cv2.resize(g, (320, 180)).astype(np.float32)
        if last is not None and np.abs(small - last).mean() < config.MIN_CHANGE:
            continue
        keep.append(frame)
        last = small
    print(f"{len(cands)} windows, {len(keep)} sharp distinct frames", flush=True)

    from ultralytics import SAM, YOLO
    yolo, sam = YOLO(config.YOLO_MODEL), SAM(config.SAM_MODEL)
    kernel = np.ones((2 * config.MASK_DILATE_PX + 1,) * 2, np.uint8)
    out = WORK / "input" / name
    out.mkdir(parents=True, exist_ok=True)
    prev, n = None, 0
    for i, img in enumerate(keep):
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
        mask[people_mask(det, mask.shape) > 0] = 0
        jpg = out / f"{name}_{i:04d}.jpg"
        cv2.imwrite(str(jpg), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
        cv2.imwrite(str(jpg) + ".mask.png", mask)
        prev, n = box, n + 1
    print(f"{n} frames with ship mask -> {out}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
