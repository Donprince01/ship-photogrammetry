"""Frames + ship masks from chosen time ranges of one video.

    python tools_video_frames.py <video.mp4> <start-end> [<start-end> ...] [--every 0.5] [--out data2]

Each range (seconds, e.g. 31.5-35.5) becomes its own shot folder <video>_sNNN (shots may differ in
zoom), keeping the sharpest frame of every --every seconds. Masks follow step3_masks: YOLO finds the
boat, SAM 2 cuts it out, people are removed. When YOLO finds no boat (close views where the deck fills
the frame) SAM is seeded with points in the lower middle of the picture instead.
Writes <out>/frames/<shot>/*.jpg, <out>/masks/<shot>/<frame>_mask.png and a contact sheet per shot
in <out>/contact_sheets. Existing shot folders are never overwritten (next free shot number is used).
"""
import argparse, json
from pathlib import Path
import cv2
import numpy as np
import config
from step3_masks import clean_mask, people_mask, BOAT, PERSON


def sharp(img):
    g = cv2.cvtColor(cv2.resize(img, (960, 540)), cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(g, cv2.CV_64F).var()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path); ap.add_argument("ranges", nargs="+")
    ap.add_argument("--every", type=float, default=0.5); ap.add_argument("--out", type=Path, default=config.ROOT / "data2")
    o = ap.parse_args()
    from ultralytics import SAM, YOLO
    yolo, sam = YOLO(config.YOLO_MODEL), SAM(config.SAM_MODEL)
    vid = o.video.stem
    cap = cv2.VideoCapture(str(o.video)); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    kernel = np.ones((2 * config.MASK_DILATE_PX + 1,) * 2, np.uint8)
    n = 0; report = {}
    for rng in o.ranges:
        a, b = map(float, rng.split("-"))
        while (o.out / "frames" / f"{vid}_s{n:03d}").exists(): n += 1
        shot = f"{vid}_s{n:03d}"; n += 1
        fdir, mdir = o.out / "frames" / shot, o.out / "masks" / shot
        fdir.mkdir(parents=True); mdir.mkdir(parents=True)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(a * fps))
        win = max(1, int(round(o.every * fps))); best, k, kept, sheet = None, 0, [], []
        for i in range(int(a * fps), int(b * fps)):
            ok, img = cap.read()
            if not ok: break
            s = sharp(img)
            if best is None or s > best[0]: best = (s, img)
            if (i - int(a * fps)) % win == win - 1:
                img = best[1]; best = None
                det = yolo(img, classes=[BOAT, PERSON], conf=0.25, verbose=False)[0]
                boxes = []
                if det.boxes is not None:
                    cls = det.boxes.cls.cpu().numpy().astype(int); boxes = det.boxes.xyxy.cpu().numpy()[cls == BOAT]
                h, w = img.shape[:2]
                if len(boxes):
                    bx = boxes[np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))]
                    res = sam(img, bboxes=[bx.tolist()], verbose=False)[0]; how = "box"
                else:
                    pts = [[w * 0.5, h * 0.6], [w * 0.4, h * 0.75], [w * 0.6, h * 0.75]]
                    res = sam(img, points=[pts], labels=[[1, 1, 1]], verbose=False)[0]; how = "points"
                if res.masks is None or len(res.masks.data) == 0: continue
                m = (res.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
                if m.shape != (h, w): m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                m = clean_mask(m)
                if (m > 0).mean() < config.MIN_SHIP_AREA: continue
                m = cv2.dilate(m, kernel); m[people_mask(det, m.shape) > 0] = 0
                name = f"{shot}_{k:04d}"; k += 1
                cv2.imwrite(str(fdir / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(str(mdir / f"{name}_mask.png"), m)
                kept.append(name)
                vis = img.copy(); vis[m == 0] = (vis[m == 0] * 0.35).astype(np.uint8)
                sm = cv2.resize(vis, (384, 216)); cv2.putText(sm, f"{name[-4:]} {how}", (5, 20), 0, 0.6, (0, 255, 255), 2)
                sheet.append(sm)
        report[shot] = {"range_s": rng, "frames": len(kept)}
        if sheet:
            while len(sheet) % 4: sheet.append(np.zeros_like(sheet[0]))
            (o.out / "contact_sheets").mkdir(exist_ok=True)
            cv2.imwrite(str(o.out / "contact_sheets" / f"{shot}.jpg"),
                        np.vstack([np.hstack(sheet[i:i + 4]) for i in range(0, len(sheet), 4)]))
        print(shot, rng, len(kept), "frames", flush=True)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
