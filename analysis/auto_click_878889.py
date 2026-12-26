"""Candidate automatic clicks for points 87/88/89 (2026-12-19): project the solved points into photos whose BA12 camera
fits the user's own clicks in that photo (>= 6 clicks, median <= max(4 px, 0.5 % of width), clicks within 6 m of the
target <= 6 px), not clicked yet, inside the frame, on the ship mask, not hidden behind the run27 model, <= 5 cm/px.
Skips photos with camera remarks and photos the v5 trust list drops or keeps out of the mask loss.
Writes <out>.csv (candidates, numbered) and contact sheets <out>_<point>.jpg with user-clicked reference crops first."""
import csv, ntpath, sys, json, collections, numpy as np, torch, cv2
from pathlib import Path
sys.path.insert(0, "work-rs-data2/points_tool")
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
import tools_sil_eval as E
import points_tool as T
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.10)
out = sys.argv[1]
def proj(key, X):
    R, t, (f, cx, cy, kk) = seed[key]; q = R @ X + t; a, b = q[0] / q[2], q[1] / q[2]; d = 1 + kk * (a * a + b * b)
    return np.array([f * a * d + cx, f * b * d + cy]), q[2], f
P = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{BA}/ba-points.csv", encoding="utf-8"))}
P.update({r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open("work-rs-data2/shipsdf/cp_overrides_20261219b.csv", encoding="utf-8"))})
targets = ["point 87", "point 88", "point 89"]
clicks = collections.defaultdict(dict)
for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")):
    if len(r) >= 4: clicks[ntpath.basename(r[0]).casefold()][r[1].strip()] = np.array([float(r[2]), float(r[3])])
st = json.load(open("work-rs-data2/points_tool/points_tool_settings.json", encoding="utf-8-sig"))
rem = {ntpath.basename(k).casefold(): (v if isinstance(v, list) else [v]) for k, v in st.get("image_remarks", {}).items()}
bad_rem = lambda rs: any(("camera" in x.casefold()) or ("fail" in x.casefold()) or ("no mesh" in x.casefold()) for x in rs)
trust = {l.split("\t")[0].casefold(): float(l.split("\t")[1]) for l in open("work-rs-data2/shipsdf/photo_trust_ba12_v5.txt", encoding="utf-8") if "\t" in l}
photos, _ = T.catalog()
V, F = E.read_obj("work-rs-data2/shipsdf/run27/sdf_final.obj", False)
F = F[V[F].mean(1)[:, 2] >= 4.7]
Sp = E.surface_samples(V, F, 12_000_000, dev)
cand, stats = [], collections.Counter()
for key, ph in sorted(photos.items()):
    if key not in seed or key not in pin: continue
    if bad_rem(rem.get(key, [])): stats["camera remark"] += 1; continue
    if trust.get(key, 0) > 0.1: stats["trust v5 > 0.1"] += 1; continue
    own = [(l, uv) for l, uv in clicks[key].items() if l in P and l not in targets]
    e = {l: np.linalg.norm(proj(key, P[l])[0] - uv) for l, uv in own}
    c = pin[key]; W, H = c["w"], c["h"]
    if len(e) < 6 or np.median(list(e.values())) > max(4.0, 0.005 * W): stats["camera does not fit own clicks"] += 1; continue
    dep = None
    for lab in targets:
        if lab in clicks[key]: continue
        uv, z, f = proj(key, P[lab])
        if z < 1 or not (0.03 * W < uv[0] < 0.97 * W and 0.03 * H < uv[1] < 0.97 * H): continue
        if z / f > 0.05: stats["too far"] += 1; continue
        near = [e[l] for l in e if np.linalg.norm(P[l] - P[lab]) < 6]
        if near and max(near) > 6: stats["camera off near the point"] += 1; continue
        m = cv2.imread(str(Path(BA) / "fusion-masks-orig" / (c["name"] + ".png")), cv2.IMREAD_GRAYSCALE)
        if m is None: continue
        mu, mv = int(uv[0] * m.shape[1] / W), int(uv[1] * m.shape[0] / H)
        if m[max(0, mv - 1):mv + 2, max(0, mu - 1):mu + 2].min() < 128: stats["off the mask"] += 1; continue
        s = min(1.0, 1600 / max(W, H))
        if dep is None: dep = E.render_depth(Sp, c, s, dev).cpu().numpy()
        Xc = c["R"] @ P[lab] + c["t"]; pu, pv = int((c["fx"] * Xc[0] / Xc[2] + c["cx"]) * s), int((c["fy"] * Xc[1] / Xc[2] + c["cy"]) * s)
        win = dep[max(0, pv - 2):pv + 3, max(0, pu - 2):pu + 3]; win = win[np.isfinite(win)]
        if len(win) < 5: stats["no model surface there"] += 1; continue
        if np.median(win) < Xc[2] - 0.3: stats["hidden behind the model"] += 1; continue
        cand.append(dict(point=lab, key=key, path=str(ph.path), u=uv[0], v=uv[1], m_px=z / f, cam_px=float(np.median(list(e.values()))), n_own=len(e)))
print("skipped:", dict(stats))
for lab in targets: print(lab, sum(1 for x in cand if x["point"] == lab), "candidates;", sum(1 for k in clicks if lab in clicks[k]), "user clicks")
with open(out + ".csv", "w", newline="", encoding="utf-8") as fo:
    w = csv.writer(fo); w.writerow(["idx", "point", "photo", "u", "v", "m_per_px", "camera_px", "own_clicks"])
    for i, x in enumerate(cand): w.writerow([i, x["point"], x["path"], f"{x['u']:.2f}", f"{x['v']:.2f}", f"{x['m_px']:.4f}", f"{x['cam_px']:.1f}", x["n_own"]])
def crop(path, u, v, m_px, label, col):
    im = cv2.imread(path)
    if im is None: return np.zeros((230, 230, 3), np.uint8)
    h = int(np.clip(1.6 / max(m_px, 1e-4), 30, 150))
    x0, y0 = int(u) - h, int(v) - h
    pad = cv2.copyMakeBorder(im, h, h, h, h, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    cr = cv2.resize(pad[y0 + h:y0 + 3 * h, x0 + h:x0 + 3 * h], (230, 230), interpolation=cv2.INTER_CUBIC)
    for a, b in (((115, 95), (115, 108)), ((115, 122), (115, 135)), ((95, 115), (108, 115)), ((122, 115), (135, 115))):
        cv2.line(cr, a, b, col, 2)
    cv2.rectangle(cr, (0, 0), (229, 16), (0, 0, 0), -1); cv2.putText(cr, label[:38], (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
    return cr
for lab in targets:
    tiles = []
    refs = [(k, clicks[k][lab]) for k in clicks if lab in clicks[k] and k in seed and k in photos]
    refs = [(k, uv) for k, uv in refs if np.linalg.norm(proj(k, P[lab])[0] - uv) < 4][:6]
    for k, uv in refs:
        _, z, f = proj(k, P[lab]); tiles.append(crop(str(photos[k].path), uv[0], uv[1], z / f, "USER " + k, (0, 255, 0)))
    for i, x in enumerate(cand):
        if x["point"] == lab: tiles.append(crop(x["path"], x["u"], x["v"], x["m_px"], f"#{i} {x['key']}", (0, 0, 255)))
    rows = [np.hstack(tiles[i:i + 6] + [np.zeros((230, 230, 3), np.uint8)] * (6 - len(tiles[i:i + 6]))) for i in range(0, len(tiles), 6)]
    if rows: cv2.imwrite(f"{out}_{lab.split()[-1]}.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("wrote", out + ".csv and sheets")
