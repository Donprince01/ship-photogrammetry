"""Contact sheet of the towing-pin area in every photo the texture tool uses (run31 photos minus dropped, trust <= 0.6),
to see in which photos the pins are raised. The pin volume (BA12) is outlined in red; tiles numbered.
usage: pins_sheet.py <out_prefix> [--min 30]"""
import sys, json, numpy as np, cv2, torch
from pathlib import Path
sys.path.insert(0, ".")
from tools_sil_eval import read_cameras

BA = Path("work-rs-data2/control-mesh-ba12")
a = sys.argv[1:]
mn = float(a[a.index("--min") + 1]) if "--min" in a else 30
out = a[0]
BOX = np.array([[x, y, z] for x in (11.4, 14.6) for y in (-1.6, 1.6) for z in (7.47, 9.3)])
ck = torch.load("work-rs-data2/shipsdf/run31/model.pt", map_location="cpu", weights_only=False)
drop = set(n for n, d in zip(ck["names"], ck.get("drop", [False] * len(ck["names"]))) if d)
trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open("work-rs-data2/shipsdf/photo_trust_ba12_v4.txt", encoding="utf-8") if "\t" in l}
ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8"))
cams = [c for c in read_cameras(BA) if c["name"] in set(ck["names"]) - drop and trust.get(c["name"], 0) <= 0.6]
for c in cams:
    if c["name"] in ov:
        e = ov[c["name"]]; c.update(R=np.array(e["R"]), t=np.array(e["t"]), fx=e["fx"], fy=e["fy"], cx=e["cx"], cy=e["cy"])
tiles, rows = [], []
for c in cams:
    q = BOX @ c["R"].T + c["t"]
    if (q[:, 2] < 0.3).any():
        continue
    u = c["fx"] * q[:, 0] / q[:, 2] + c["cx"]; v = c["fy"] * q[:, 1] / q[:, 2] + c["cy"]
    if u.max() < 0 or u.min() > c["w"] or v.max() < 0 or v.min() > c["h"]:
        continue
    hgt = v.max() - v.min()
    if hgt < mn:
        continue
    img = cv2.imdecode(np.fromfile(str(BA / "dense/images" / c["name"]), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        continue
    pad = 0.35 * max(u.max() - u.min(), hgt)
    u0, v0 = int(max(0, u.min() - pad)), int(max(0, v.min() - pad)); u1, v1 = int(min(c["w"], u.max() + pad)), int(min(c["h"], v.max() + pad))
    if u1 - u0 < 10 or v1 - v0 < 10:
        continue
    crop = img[v0:v1, u0:u1].copy()
    hull = cv2.convexHull(np.c_[u - u0, v - v0].astype(np.int32))
    cv2.polylines(crop, [hull], True, (0, 0, 255), max(1, int(crop.shape[0] / 200)))
    s = 220 / crop.shape[0]
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), 220), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    crop = crop[:, :330] if crop.shape[1] > 330 else cv2.copyMakeBorder(crop, 0, 0, 0, 330 - crop.shape[1], cv2.BORDER_CONSTANT)
    k = len(rows)
    cv2.rectangle(crop, (0, 0), (330, 16), (0, 0, 0), -1)
    cv2.putText(crop, f"{k} {c['name'][:34]}", (3, 12), 0, 0.38, (0, 255, 0), 1)
    rows.append((k, c["name"], round(float(hgt)), [round(float(x)) for x in (u.min(), v.min(), u.max(), v.max())]))
    tiles.append(crop)
print(len(tiles), "photos see the pin volume (>= %d px tall)" % mn)
per = 48
for p in range(0, len(tiles), per):
    t = tiles[p:p + per]
    t += [np.zeros_like(t[0])] * ((-len(t)) % 6)
    sheet = np.vstack([np.hstack(t[i:i + 6]) for i in range(0, len(t), 6)])
    cv2.imwrite(f"{out}_{p // per}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", f"{out}_{p // per}.jpg")
json.dump(rows, open(f"{out}.json", "w"), indent=0)
