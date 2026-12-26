import sys, csv, json, ntpath, re, numpy as np, cv2
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry/work-rs-data2/points_tool")
import points_tool as T
S = "C:/Projects/Turva-Photogrammetry/scratch"
photos, _ = T.catalog()
rem = json.load(open(T.SETTINGS, encoding="utf-8"))["image_remarks"]
keys = [k for k, v in rem.items() if "camera wrong" in v]
norm = lambda k: re.sub(r"[^\x00-\x7f]", "_", k.casefold())
ba = {norm(ntpath.basename(r["image"])): r for r in csv.DictReader(open("work-rs-data2/control-mesh-ba12/ba-cameras.csv", encoding="utf-8"))}
wrong_list = {ntpath.basename(l.strip()).casefold() for l in open("work-rs-data2/cameras_wrong_user.txt", encoding="utf-8-sig") if l.strip()}
tiles = []
for k in keys:
    r = ba.get(norm(k))
    info = f"{r['status']} clicks {r['clicks']} err {r['err_before']}->{r['err_after']} px ties {r['ties']}" if r else "not in BA12"
    print(f"{k:52s} {info:55s} in cameras_wrong_user.txt: {k in wrong_list}  remarks: {rem[k]}")
    im = cv2.imdecode(np.fromfile(photos[k].path, np.uint8), cv2.IMREAD_COLOR) if k in photos else None
    rp = T.RENDERS / f"{k}.png"
    if im is None: continue
    if rp.is_file():
        rd = cv2.resize(cv2.imdecode(np.fromfile(rp, np.uint8), cv2.IMREAD_COLOR), (im.shape[1], im.shape[0]))
        edges = cv2.Canny(cv2.cvtColor(rd, cv2.COLOR_BGR2GRAY), 30, 90)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
        im = cv2.addWeighted(im, 0.75, rd, 0.25, 0); im[edges > 0] = (0, 0, 255)
    s = 600 / im.shape[1]; t = cv2.resize(im, None, fx=s, fy=s)
    t = cv2.copyMakeBorder(t, 0, max(0, 360 - t.shape[0]), 0, 0, cv2.BORDER_CONSTANT)[:360]
    cv2.putText(t, f"{k[:40]}  {info[:24]}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    tiles.append(t)
rows = [np.hstack(tiles[i:i + 2] + [np.zeros_like(tiles[0])] * (2 - len(tiles[i:i + 2]))) for i in range(0, len(tiles), 2)]
cv2.imwrite(f"{S}/camwrong_sheet.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85]); print(len(tiles), "tiles")
