"""81/82 redefined (2026-12-19, user OK): top AFT corner of the TURVA name board's frame, port/stbd. Picture for the user,
rough position from both photos (82 mirrored, starboard camera offset corrected as for 83/84), Rhino script."""
import csv, json, sys, numpy as np, torch, cv2
import tools_shipsdf as T
S = "C:/Projects/Turva-Photogrammetry/scratch"
D = "work-rs-data2/points_tool/suggested_points_20261218"
PORT = ("work-rs-data2/by_angle/port/ep_vartiolaiva-turva.jpg", (2782.0, 1423.0), (2685, 1423, 2782, 1452))
STBD = ("work-rs-data2/by_angle/stbd/commons_Turva_Lippujuhlan_päivän_2017_laivastoesittely_11.jpg", (3089.0, 2060.0), (3089, 2060, 3188, 2088))
def imread(p): return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
YEL, BLK = (0, 230, 255), (0, 0, 0)
def label(im, text, org, scale=0.8):
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(im, (org[0] - 4, org[1] - h - 6), (org[0] + w + 4, org[1] + b + 2), BLK, -1)
    cv2.putText(im, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, YEL, 2, cv2.LINE_AA)
rows = []
for (path, (u, v), (bx0, by0, bx1, by1)), name, side in ((PORT, "point 81", "PORT"), (STBD, "point 82", "STBD")):
    B = imread(path)
    cx0, cy0 = int(u) - 450 + (60 if side == "PORT" else 150), int(v) - 230
    ctx = B[cy0:cy0 + 400, cx0:cx0 + 900].copy()
    cv2.rectangle(ctx, (bx0 - cx0 - 4, by0 - cy0 - 4), (bx1 - cx0 + 4, by1 - cy0 + 4), YEL, 2)
    p = (int(u) - cx0, int(v) - cy0); cv2.circle(ctx, p, 7, YEL, 2)
    a = (p[0] + (90 if side == "PORT" else -150), p[1] - 70); cv2.line(ctx, (a[0] + (0 if side == "PORT" else 140), a[1] + 6), (p[0] + (6 if side == "PORT" else -6), p[1] - 6), YEL, 2)
    label(ctx, name, a)
    label(ctx, f"{side} - " + path.split("/")[-1][:44], (8, 392), 0.5)
    zx0, zy0 = int(u) - (110 if side == "PORT" else 40), int(v) - 25
    zoom = cv2.resize(B[zy0:zy0 + 70, zx0:zx0 + 150], (600, 280), interpolation=cv2.INTER_CUBIC)
    q = (int((u - zx0) * 4), int((v - zy0) * 4)); cv2.circle(zoom, q, 9, YEL, 2)
    label(zoom, "top AFT corner of the board frame", (8, 268), 0.6)
    zoom = cv2.copyMakeBorder(zoom, 0, 120, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    label(zoom, f"{name} ({side})", (12, 320), 0.8)
    label(zoom, "bow is " + ("LEFT" if side == "PORT" else "RIGHT") + " in this photo", (12, 360), 0.6)
    rows.append(np.hstack([ctx, zoom]))
out = np.vstack(rows)
cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(f"{D}/points_81_82_nameboard.jpg")
print("picture", out.shape)
# rough position
cams = np.load(f"{S}/cams_81_86.npy", allow_pickle=True)[0]
est = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(f"{S}/est_81_86_b.csv", encoding="utf-8"))}
def ray(cam, uv):
    R, t, (f, cx, cy, kk) = cam; a, b = (uv[0] - cx) / f, (uv[1] - cy) / f
    C = -R.T @ t; Dd = R.T @ np.array([a, b, 1.0]); return C, Dd / np.linalg.norm(Dd)
C1, D1 = ray(cams["ep_vartiolaiva-turva.jpg"], PORT[1])
C2, D2 = ray(cams["commons_turva_lippujuhlan_p_iv_n_2017_laivastoesittely_11.jpg"], STBD[1])
M = np.diag([1, -1, 1.0]); C2m, D2m = M @ C2, M @ D2
sh = ((est["point 81"] - M @ est["point 82"]) + (est["point 85"] - M @ est["point 86"])) / 2; sh[1] = 0
for nm, off in (("no correction", np.zeros(3)), ("offset corrected", sh)):
    Cm = C2m + off; w = C1 - Cm; a, b, c, d, e = D1 @ D1, D1 @ D2m, D2m @ D2m, D1 @ w, D2m @ w
    s = (b * e - c * d) / (a * c - b * b); u_ = (a * e - b * d) / (a * c - b * b); P = (C1 + s * D1 + Cm + u_ * D2m) / 2
    print(f"{nm}: BA ({P[0]:.3f}, {P[1]:.3f}, {P[2]:.3f}), gap {np.linalg.norm(C1 + s * D1 - Cm - u_ * D2m) * 100:.0f} cm, rays {np.degrees(np.arccos(abs(D1 @ D2m))):.1f} deg apart")
for yv in (6.8, 7.0, 7.2):
    q1 = C1 + (yv - C1[1]) / D1[1] * D1; print(f"  port ray at y {yv}: x {q1[0]:.3f} z {q1[2]:.3f}")
np.save(f"{S}/nameboard_P.npy", P)
