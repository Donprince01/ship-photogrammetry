"""Step 2: split each video into shots and keep sharp, non-duplicate frames.

Every shot is a separate folder (<video>_sNNN) because each shot may use a
different camera or zoom; Metashape later gives every shot its own lens
calibration. Your own photos in data/photos are copied in as one group each.
"""
import shutil

import cv2
import numpy as np

import config


def hist(frame):
    hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [32, 16], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def sharpness(grey720):
    return cv2.Laplacian(grey720, cv2.CV_64F).var()


def grey720(frame):
    h, w = frame.shape[:2]
    s = 720.0 / h
    return cv2.cvtColor(cv2.resize(frame, (int(w * s), 720)), cv2.COLOR_BGR2GRAY)


def process_video(path, start, end):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if start:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    window = max(1, int(round(fps * config.SAMPLE_EVERY_S)))

    shots, cur, prev_h = [], [], None
    best = None           # (sharpness, frame) within current window
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if end and t > end:
            break
        h = hist(frame)
        if prev_h is not None and cv2.compareHist(prev_h, h, cv2.HISTCMP_CORREL) < config.SCENE_CUT_CORR:
            if best:
                cur.append(best)
            shots.append(cur)
            cur, best = [], None
        prev_h = h
        g = grey720(frame)
        s = sharpness(g)
        if best is None or s > best[0]:
            best = (s, frame, g)
        idx += 1
        if idx % window == 0 and best:
            cur.append(best)
            best = None
    if best:
        cur.append(best)
    shots.append(cur)
    cap.release()
    min_windows = config.MIN_SHOT_S / config.SAMPLE_EVERY_S
    return [s for s in shots if len(s) >= min_windows]


def select_frames(candidates):
    keep, last = [], None
    for s, frame, g in candidates:
        if s < config.MIN_SHARPNESS:
            continue
        small = cv2.resize(g, (320, 180)).astype(np.float32)
        if last is not None and np.abs(small - last).mean() < config.MIN_CHANGE:
            continue
        keep.append(frame)
        last = small
    if len(keep) > config.MAX_FRAMES_PER_SHOT:
        step = len(keep) / config.MAX_FRAMES_PER_SHOT
        keep = [keep[int(i * step)] for i in range(config.MAX_FRAMES_PER_SHOT)]
    return keep


def main():
    config.FRAME_DIR.mkdir(parents=True, exist_ok=True)
    for v in config.VIDEOS:
        vid = v["id"]
        files = list(config.VIDEO_DIR.glob(f"{vid}.*"))
        if not files:
            print(f"[skip] {vid}: not downloaded")
            continue
        if any(config.FRAME_DIR.glob(f"{vid}_s*")):
            print(f"[skip] {vid}: frames exist (delete data/frames/{vid}_s* to redo)")
            continue
        shots = process_video(files[0], v.get("start"), v.get("end"))
        total = 0
        for si, cand in enumerate(shots):
            frames = select_frames(cand)
            if len(frames) < 3:
                continue
            d = config.FRAME_DIR / f"{vid}_s{si:03d}"
            d.mkdir(exist_ok=True)
            for fi, f in enumerate(frames):
                cv2.imwrite(str(d / f"{vid}_s{si:03d}_{fi:04d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 97])
            total += len(frames)
        print(f"[ok] {vid}: {len(shots)} shots, {total} frames kept")

    # Own photos: each photo becomes its own one-image group
    photos = [p for p in config.PHOTO_DIR.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")]
    for p in photos:
        d = config.FRAME_DIR / f"photo_{p.stem}"
        d.mkdir(exist_ok=True)
        shutil.copy2(p, d / p.name)
    if photos:
        print(f"[ok] {len(photos)} reference photos added")


if __name__ == "__main__":
    main()
