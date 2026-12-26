"""Where are 83/84 (aft outer end of the wheelhouse roof edge)?  (1) run26 surface: half-breadth near the roof top vs x;
(2) ray 83 (port photo) and mirrored ray 84 (stbd photo): closest approach; (3) where ray 83 meets the model's roof side;
(4) wide crops of both photos around the marks."""
import csv, numpy as np, torch, cv2
S = "C:/Projects/Turva-Photogrammetry/scratch"
exec(open(f"{S}/diag_side.py", encoding="utf-8").read().split("rows = list(")[0])
import tools_sil_eval as E
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.08)
V, F = E.read_obj("work-rs-data2/shipsdf/run26/sdf_final.obj", False)
c = V[F].mean(1); F = F[(c[:, 0] > 40) & (c[:, 0] < 60) & (c[:, 2] > 19)]
Sp = E.surface_samples(V, F, 4_000_000, dev).cpu().numpy()
print("run26 surface: max |y| (m) by x, in height bands (BA z)")
print("   x     " + "  ".join(f"z{lo:.1f}-{lo + 0.4:.1f}" for lo in np.arange(21.2, 23.0, 0.4)))
for x0 in np.arange(44.5, 54.6, 0.5):
    row = []
    for lo in np.arange(21.2, 23.0, 0.4):
        m = (np.abs(Sp[:, 0] - x0) < 0.25) & (Sp[:, 2] >= lo) & (Sp[:, 2] < lo + 0.4)
        row.append(f"{np.abs(Sp[m, 1]).max():7.2f}/{np.abs(Sp[m & (Sp[:, 1] > 0), 1]).max() if (m & (Sp[:, 1] > 0)).any() else 0:4.2f}" if m.any() else "     -     ")
    print(f"  {x0:5.1f}  " + "  ".join(row))
cams = np.load(f"{S}/cams_81_86.npy", allow_pickle=True)[0]
def ray(cam, uv):
    R, t, (f, cx, cy, kk) = cam; a, b = (uv[0] - cx) / f, (uv[1] - cy) / f; a0, b0 = a, b
    for _ in range(20):
        d = 1 + kk * (a * a + b * b); a, b = a0 / d, b0 / d
    C = -R.T @ t; D = R.T @ np.array([a, b, 1.0]); return C, D / np.linalg.norm(D)
C1, D1 = ray(cams["ep_vartiolaiva-turva.jpg"], (3090.5, 1467.0))
C2, D2 = ray(cams["commons_turva_lippujuhlan_p_iv_n_2017_laivastoesittely_11.jpg"], (2790.0, 2088.0))
M = np.diag([1, -1, 1.0]); C2m, D2m = M @ C2, M @ D2
ang = np.degrees(np.arccos(abs(D1 @ D2m)))
w = C1 - C2m; a, b, cc, d, e = D1 @ D1, D1 @ D2m, D2m @ D2m, D1 @ w, D2m @ w
s = (b * e - cc * d) / (a * cc - b * b); u = (a * e - b * d) / (a * cc - b * b)
P1, P2 = C1 + s * D1, C2m + u * D2m
print(f"ray 83 vs mirrored ray 84: {ang:.1f} deg apart; closest approach {np.linalg.norm(P1 - P2) * 100:.0f} cm at BA ({(P1 + P2)[0] / 2:.2f}, {(P1 + P2)[1] / 2:.2f}, {(P1 + P2)[2] / 2:.2f})")
print("camera directions (BA, from camera to ship):", np.round(D1, 3), np.round(D2m, 3), "(84 mirrored)")
for yv in (3.2, 3.4, 3.6, 4.0, 5.0, 6.5):
    q1 = C1 + (yv - C1[1]) / D1[1] * D1; q2 = C2m + (yv - C2m[1]) / D2m[1] * D2m
    print(f"  at y {yv:.1f}: ray 83 at x {q1[0]:.2f} z {q1[2]:.2f};  mirrored ray 84 at x {q2[0]:.2f} z {q2[2]:.2f}")
dd = np.linalg.norm(np.cross(Sp - C1, D1), axis=1); i = np.argsort(dd)[:20]
print("model surface closest to ray 83:", f"{dd[i[0]] * 100:.0f} cm, at", np.round(Sp[i[:5]], 2).tolist())
def imread(p): return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
tiles = []
for path, (u, v) in (("work-rs-data2/by_angle/port/ep_vartiolaiva-turva.jpg", (3090.5, 1467.0)), ("work-rs-data2/by_angle/stbd/commons_Turva_Lippujuhlan_päivän_2017_laivastoesittely_11.jpg", (2790.0, 2088.0))):
    B = imread(path); h = 300; x0, y0 = int(u) - h, int(v) - 200
    cr = B[y0:y0 + 400, x0:x0 + 2 * h].copy(); cv2.circle(cr, (int(u) - x0, int(v) - y0), 6, (0, 0, 255), 2)
    tiles.append(cv2.resize(cr, (900, 600), interpolation=cv2.INTER_CUBIC))
cv2.imwrite(f"{S}/roof_83_84_wide.jpg", np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
