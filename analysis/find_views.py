"""Contact sheet of a 3D box in every texture photo (run31 photos minus dropped, trust <= 0.6, align-dropped excluded),
ranked by pixel size. usage: find_views.py <out_prefix> --box x0,x1,y0,y1,z0,z1 [--min 60] [--cam "x>56"] [--max 48]"""
import sys, json, numpy as np, cv2, torch
from pathlib import Path
sys.path.insert(0, ".")
from tools_sil_eval import read_cameras
BA = Path("work-rs-data2/control-mesh-ba12")
a = sys.argv[1:]
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
out = a[0]; mn = float(opt("--min", 60)); mx = int(opt("--max", 48))
b = [float(v) for v in opt("--box", "").split(",")]
BOX = np.array([[x, y, z] for x in b[:2] for y in b[2:4] for z in b[4:]])
cond = opt("--cam", "")
ck = torch.load("work-rs-data2/shipsdf/run31/model.pt", map_location="cpu", weights_only=False)
drop = set(n for n, d in zip(ck["names"], ck.get("drop", [False] * len(ck["names"]))) if d)
trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open("work-rs-data2/shipsdf/photo_trust_ba12_v4.txt", encoding="utf-8") if "\t" in l}
ov = json.load(open("work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json", encoding="utf-8"))
al = json.load(open("work-rs-data2/shipsdf/click_align_run31.json", encoding="utf-8"))
bad = {n for n, e in al.items() if isinstance(e, dict) and (e.get("med_before_px", 0) > 40 or e.get("med_after_px", 0) > 12)}
cams = [c for c in read_cameras(BA) if c["name"] in set(ck["names"]) - drop and trust.get(c["name"], 0) <= 0.6 and c["name"] not in bad]
for c in cams:
    if c["name"] in ov:
        e = ov[c["name"]]; c.update(R=np.array(e["R"]), t=np.array(e["t"]), fx=e["fx"], fy=e["fy"], cx=e["cx"], cy=e["cy"])
res = []
for c in cams:
    C = -c["R"].T @ c["t"]; x, y, z = C
    if cond and not eval(cond):
        continue
    q = BOX @ c["R"].T + c["t"]
    if (q[:, 2] < 0.3).any():
        continue
    u = c["fx"] * q[:, 0] / q[:, 2] + c["cx"]; v = c["fy"] * q[:, 1] / q[:, 2] + c["cy"]
    if u.max() < 0 or u.min() > c["w"] or v.max() < 0 or v.min() > c["h"]:
        continue
    hgt = max(v.max() - v.min(), u.max() - u.min())
    if hgt < mn:
        continue
    res.append((hgt, c, u, v, C))
res.sort(key=lambda r: -r[0])
tiles, rows = [], []
for hgt, c, u, v, C in res[:mx]:
    img = cv2.imdecode(np.fromfile(str(BA / "dense/images" / c["name"]), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        continue
    pad = 0.15 * hgt
    u0, v0 = int(max(0, u.min() - pad)), int(max(0, v.min() - pad)); u1, v1 = int(min(c["w"], u.max() + pad)), int(min(c["h"], v.max() + pad))
    if u1 - u0 < 10 or v1 - v0 < 10:
        continue
    crop = img[v0:v1, u0:u1].copy()
    s = 260 / crop.shape[0]
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), 260), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    crop = crop[:, :400] if crop.shape[1] > 400 else cv2.copyMakeBorder(crop, 0, 0, 0, 400 - crop.shape[1], cv2.BORDER_CONSTANT)
    k = len(rows)
    cv2.rectangle(crop, (0, 0), (400, 16), (0, 0, 0), -1)
    cv2.putText(crop, f"{k} {c['name'][:40]}", (3, 12), 0, 0.4, (0, 255, 0), 1)
    rows.append((k, c["name"], round(float(hgt)), [round(float(t), 1) for t in C]))
    tiles.append(crop)
print(len(res), "photos; showing", len(tiles))
for r in rows:
    print(r)
per = 24
for p in range(0, len(tiles), per):
    t = tiles[p:p + per]
    t += [np.zeros_like(t[0])] * ((-len(t)) % 4)
    sheet = np.vstack([np.hstack(t[i:i + 4]) for i in range(0, len(t), 4)])
    cv2.imwrite(f"{out}_{p // per}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", f"{out}_{p // per}.jpg")
