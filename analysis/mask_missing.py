"""Masks for the by_angle images that have none. Auto: YOLO boat box + SAM. Manual: SAM point prompts
(json {name: {"pos": [[x,y],...], "neg": [[x,y],...]}} in fractions of width/height), union of per-point masks
minus the negative-point masks. Writes <img>.jpg.mask.png (white = ship) only with "write"; always a preview sheet."""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, r"C:\Projects\Turva-Photogrammetry")
import config
from ultralytics import SAM, YOLO
from step3_masks import clean_mask, people_mask
from tools_auto_cp import imread_u

B = Path(r"C:\Projects\Turva-Photogrammetry\work-rs-data2\by_angle")
SP = Path(__file__).parent
manual = json.loads((SP / "mask_points.json").read_text()) if (SP / "mask_points.json").exists() else {}
write = "write" in sys.argv
only = [a for a in sys.argv[1:] if a != "write"]
miss = [p for p in sorted(B.rglob("*.jpg")) if p.parent.name not in ("_doubles", "unplaced")
        and (not p.with_name(p.name + ".mask.png").exists() or p.name in manual)]
if only: miss = [p for p in miss if p.name in only]
yolo, sam = YOLO(config.YOLO_MODEL), SAM(config.SAM_MODEL)
tiles = []
for p in miss:
    img = imread_u(str(p)); h, w = img.shape[:2]
    det = yolo(img, classes=[8, 0], conf=0.25, verbose=False)[0]
    m = None
    if p.name in manual:
        spec = manual[p.name]; acc = np.ones((h, w), bool) if spec.get("base") == "all" else np.zeros((h, w), bool)
        for key, sign in (("pos", 1), ("neg", -1)):
            for fx, fy in spec.get(key, []):
                r = sam(img, points=[[fx * w, fy * h]], labels=[1], verbose=False)[0]
                if r.masks is None or len(r.masks.data) == 0: continue
                mm = cv2.resize(r.masks.data[0].cpu().numpy().astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                if sign > 0 and mm.mean() > spec.get("max_area", 1.0): continue   # point landed on sea/sky
                acc = acc | mm if sign > 0 else acc & ~mm
        if "add_poly" in spec:
            poly = np.zeros((h, w), np.uint8)
            cv2.fillPoly(poly, [np.array([[fx * w, fy * h] for fx, fy in spec["add_poly"]], np.int32)], 1)
            acc = acc | (poly > 0)
        for key, keep in (("keep_poly", True), ("cut_poly", False)):
            if key in spec:
                poly = np.zeros((h, w), np.uint8)
                cv2.fillPoly(poly, [np.array([[fx * w, fy * h] for fx, fy in spec[key]], np.int32)], 1)
                acc = acc & (poly > 0) if keep else acc & (poly == 0)
        m = acc.astype(np.uint8) * 255; how = "points"
    else:
        cls = det.boxes.cls.cpu().numpy().astype(int) if det.boxes is not None else np.array([])
        boxes = det.boxes.xyxy.cpu().numpy()[cls == 8] if len(cls) else []
        if len(boxes):
            box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            r = sam(img, bboxes=[box.tolist()], verbose=False)[0]
            m = cv2.resize((r.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
            m = clean_mask(m); how = "yolo+sam"
    if m is None:
        m = np.zeros((h, w), np.uint8); how = "NONE"
    k = 2 * config.MASK_DILATE_PX + 1
    m = cv2.dilate(m, np.ones((k, k), np.uint8))
    m[people_mask(det, m.shape) > 0] = 0
    if write and how != "NONE":
        ok, buf = cv2.imencode(".png", m); buf.tofile(str(p.with_name(p.name + ".mask.png")))
    t = cv2.resize(img, (400, int(400 * h / w))); mt = cv2.resize(m, (t.shape[1], t.shape[0])) < 128
    t[mt] = (t[mt] * 0.25).astype(np.uint8)
    t = cv2.copyMakeBorder(t, 0, max(0, 300 - t.shape[0]), 0, 0, cv2.BORDER_CONSTANT)[:300]
    cv2.putText(t, f"{p.name[:34]} {how} {(m > 0).mean():.0%}", (3, 290), 0, 0.42, (0, 255, 255), 1)
    tiles.append(t); print(p.parent.name, p.name, how, f"{(m > 0).mean():.0%}")
while len(tiles) % 5: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(str(SP / "mask_preview.jpg"), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]))
