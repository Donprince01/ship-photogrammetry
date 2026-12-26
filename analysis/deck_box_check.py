"""Draw the projected deck boxes of Data.set_deck (tools_shipsdf) and the deck control points on a few marked photos."""
import json, sys
import cv2, numpy as np
import tools_shipsdf as T
from tools_sil_eval import read_cameras

BA = "work-rs-data2/control-mesh-ba12"
out = sys.argv[1]
names = sys.argv[2:]
photos = {}
for l in open("work-rs-data2/shipsdf/deck_photos_20261219.tsv", encoding="utf-8"):
    f = l.rstrip("\n").split("\t")
    if len(f) >= 2 and not l.startswith("#"):
        photos[f[0]] = f[1].split(",")
zones = json.load(open("work-rs-data2/shipsdf/deck_zones_ba12.json", encoding="utf-8"))
cams = {c["name"].casefold(): c for c in read_cameras(BA)}


class Fake:
    pass


fk = Fake()
fk.meta = []
for n in names:
    c = cams[n.casefold()]
    fk.meta.append(dict(name=c["name"], R=c["R"], C=-c["R"].T @ c["t"], fx=c["fx"], fy=c["fy"], cx=c["cx"], cy=c["cy"],
                        W=c["w"], H=c["h"], hold=False, drop=False))
T.DEV = "cpu"
npairs = T.Data.set_deck(fk, photos, zones)
pts = T.read_ba_points(BA)
groups = {"bow": [2, 23, 44, 45, 46, 47, 48, 49, 50, 51, 52, 0, 5], "rear": [33, 34, 62, 63, 64, 65, 66, 67, 75, 76, 7, 3],
          "top": [38, 39, 40, 41, 79, 80]}
col = {"bow": (0, 200, 255), "rear": (255, 120, 0), "top": (60, 255, 60)}
tiles = []
for i, m in enumerate(fk.meta):
    im = cv2.imdecode(np.fromfile(f"{BA}/dense/images/{m['name']}", np.uint8), cv2.IMREAD_COLOR)
    rows = [k for k in range(len(fk.deck_pairs)) if int(fk.deck_pairs[k]) == i]
    zs = [z for j, z in enumerate(fk.zone_names) if bool(fk.deck_of[i, j])]
    for z in zs:                      # boxes, in the order of the zones the photo is marked for
        pass
    k = 0
    for j, z in enumerate(fk.zone_names):
        if not bool(fk.deck_of[i, j]):
            continue
        # the pair rows follow the photo's zone order in the tsv; find the matching row by recomputing
    for k in rows:
        b = [float(v) for v in fk.deck_box[k]]
        cv2.rectangle(im, (int(b[0]), int(b[2])), (int(b[1]), int(b[3])), (255, 255, 255), 6)
    for z, ids in groups.items():
        for p in ids:
            X = pts.get(f"point {p}")
            if X is None:
                continue
            pc = m["R"] @ (X - m["C"])
            if pc[2] <= 0:
                continue
            u, v = m["fx"] * pc[0] / pc[2] + m["cx"], m["fy"] * pc[1] / pc[2] + m["cy"]
            cv2.circle(im, (int(u), int(v)), max(6, im.shape[1] // 250), col[z], -1)
    s = 900 / max(im.shape[:2])
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.putText(im, f"{m['name'][:40]}  {','.join(photos.get(m['name'], []))}  boxes {len(rows)}", (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(im, f"{m['name'][:40]}  {','.join(photos.get(m['name'], []))}  boxes {len(rows)}", (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    canvas = np.full((900, 900, 3), 40, np.uint8)
    canvas[:im.shape[0], :im.shape[1]] = im
    tiles.append(canvas)
while len(tiles) % 3:
    tiles.append(np.full((900, 900, 3), 40, np.uint8))
sheet = np.vstack([np.hstack(tiles[r:r + 3]) for r in range(0, len(tiles), 3)])
cv2.imwrite(out, cv2.resize(sheet, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"{npairs} boxes for {len(fk.meta)} photos -> {out}")
