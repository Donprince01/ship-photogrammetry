"""Sections (Rhino m) through the side bays and anchor pockets: the user's model (orange) vs run26 straight (white)."""
import json, sys, numpy as np, cv2
import tools_sil_eval as E
S = "C:/Projects/Turva-Photogrammetry/scratch"
tf = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json")); s_, R_, t_ = tf["s"], np.array(tf["R"]), np.array(tf["t"])
Vu, Fu = E.read_obj("work-rs-data2/usermodel/usermodel_m.obj", False)
Vr, Fr = E.read_obj("work-rs-data2/shipsdf/run26/sdf_final_straight.obj", False); Vr = (s_ * Vr @ R_.T) + t_
def section(V, F, x):
    a = V[F, 0] - x; s = np.sign(a); m = (s.min(1) < 0) & (s.max(1) > 0)
    T = V[F[m]]; A = a[m]; segs = []
    for (i, j) in ((0, 1), (1, 2), (2, 0)):
        c = (A[:, i] * A[:, j]) < 0; w = A[c, i] / (A[c, i] - A[c, j]); segs.append((np.nonzero(c)[0], T[c, i] + w[:, None] * (T[c, j] - T[c, i])))
    out = {}
    for idx, p in segs:
        for k, q in zip(idx, p): out.setdefault(k, []).append(q[1:])
    return [v for v in out.values() if len(v) == 2]
def panel(x, zr, yr=(-10, 10), px=40):
    W, H = int((yr[1] - yr[0]) * px), int((zr[1] - zr[0]) * px)
    im = np.full((H, W, 3), 25, np.uint8)
    to = lambda p: (int((p[0] - yr[0]) * px), int((zr[1] - p[1]) * px))
    for g in np.arange(np.ceil(yr[0]), yr[1] + 0.01, 1.0): cv2.line(im, to((g, zr[0])), to((g, zr[1])), (60, 60, 60) if g % 5 else (100, 100, 100), 1)
    for g in np.arange(np.ceil(zr[0]), zr[1] + 0.01, 1.0): cv2.line(im, to((yr[0], g)), to((yr[1], g)), (60, 60, 60), 1)
    for V, F, col in ((Vr, Fr, (235, 235, 235)), (Vu, Fu, (0, 140, 255))):
        for a, b in section(V, F, x): cv2.line(im, to(a), to(b), col, 2 if col[0] == 0 else 1)
    cv2.putText(im, f"Rhino x {x:.1f} m (white run26, orange your model); grid 1 m", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    for g in range(int(np.ceil(zr[0])), int(zr[1]) + 1, 2): cv2.putText(im, f"z {g}", to((yr[0] + 0.05, g + 0.1)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    return im
rows = [np.hstack([panel(x, (9.5, 19.0)) for x in (31.0, 34.0, 37.0)]), np.hstack([panel(x, (9.5, 19.0)) for x in (39.0, 40.5, 42.0)]),
        np.hstack([panel(x, (5.0, 11.5)) for x in (87.0, 88.3, 89.6)])]
w = max(r.shape[1] for r in rows); rows = [cv2.copyMakeBorder(r, 0, 4, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
cv2.imwrite(f"{S}/recess_sections.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("ok")
