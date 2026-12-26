import numpy as np, torch, cv2, csv
import tools_shipsdf as T, tools_mesh_metrics as M
def load(p):
    ck = torch.load(p, weights_only=False, map_location='cuda')
    m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).cuda(); ck["model"].setdefault("bend", torch.zeros(3, device='cuda'))
    m.load_state_dict(ck["model"]); m.eval(); return m
m6 = load('work-rs-data2/shipsdf/run6_final/model.pt')
V, F = M.read_obj('work-rs-data2/shipsdf/run7/sdf_final.obj', False)
S, N = M.samples(V, F, 20_000_000)
pts = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open("work-rs-data2/control-mesh-ba12/ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
X0, X1, Z0, Z1, px = 5.0, 95.0, 4.8, 12.0, 0.1
for side, sgn in (("port", 1), ("stbd", -1)):
    sel = (S[:, 0] > X0) & (S[:, 0] < X1) & (S[:, 2] > Z0) & (S[:, 2] < Z1) & (S[:, 1] * sgn > 3) & (N[:, 1] * sgn > 0.7)
    P = S[sel]
    with torch.no_grad():
        d = torch.cat([m6.sdf((P[k:k+200000] - T.CENTER.cuda()) / T.SCALE) for k in range(0, len(P), 200000)]) * T.SCALE
    W, H = int((X1 - X0) / px), int((Z1 - Z0) / px)
    ix = ((P[:, 0] - X0) / px).long().clamp(0, W - 1); iz = (H - 1 - ((P[:, 2] - Z0) / px).long()).clamp(0, H - 1)
    if sgn > 0: ix = W - 1 - ix        # port seen from outside: bow on the left
    idx = iz * W + ix; cnt = torch.bincount(idx, minlength=W * H).float()
    dm = (torch.bincount(idx, weights=d, minlength=W * H) / cnt.clamp(min=1)).reshape(H, W).cpu().numpy(); empty = (cnt == 0).reshape(H, W).cpu().numpy()
    t = np.clip(dm / 0.2, -1, 1)
    img = np.stack([np.clip(1 + t, 0, 1) * (t <= 0) + (t > 0), 1 - np.abs(t), np.clip(1 - t, 0, 1) * (t >= 0) + (t < 0)], -1); img[empty] = 1
    img = cv2.resize((img[:, :, ::-1] * 255).astype(np.uint8), (W * 2, H * 2), interpolation=cv2.INTER_NEAREST)
    near_cp = []
    for k, v in pts.items():
        if X0 < v[0] < X1 and Z0 < v[2] < Z1 and v[1] * sgn > 3:
            u = int((v[0] - X0) / px); u = W - 1 - u if sgn > 0 else u
            cv2.circle(img, (u * 2, int((H - 1 - (v[2] - Z0) / px) * 2)), 7, (0, 0, 0), 2); near_cp.append(k)
    a = np.abs(dm[~empty])
    print(f"{side}: run7 surface vs run6: mean |diff| {a.mean()*100:.1f} cm, 90% {np.percentile(a,90)*100:.1f} cm; run7 further out on average by {dm[~empty].mean()*100:+.1f} cm; control points shown: {near_cp}")
    cv2.putText(img, f"{side}: run 7 minus run 6 (red = run 7 further out, blue = further in, +-20 cm); circles = control points", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 160), 2)
    cv2.imwrite(f"work-rs-data2/shipsdf/eval/diff_run7_run6_{side}.jpg", img)
