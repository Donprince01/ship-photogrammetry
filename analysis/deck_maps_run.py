"""Plan maps of three decks: run 11 top height (first solid going down) above the true deck, and ties above the deck."""
import sys, json, numpy as np, torch, cv2
RUN = sys.argv[1]
import tools_shipsdf as T
from tools_sil_eval import read_cameras
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.5)
tf = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
s, R, t = float(tf["s"]), np.array(tf["R"]), np.array(tf["t"])
to_rh = lambda X: s * X @ R.T + t; to_ba = lambda X: ((X - t) / s) @ R
ck = torch.load(f"work-rs-data2/shipsdf/{RUN}/model.pt", weights_only=False, map_location=dev)
ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(dev); m.load_state_dict(ck["model"]); m.eval()
names = [c["name"] for c in read_cameras("work-rs-data2/control-mesh-ba12")]
tP, tsig, op, oc = T.load_ties("work-rs-data2/control-mesh-ba12", names, [0, -13, 4.6], [104, 13, 40])
scene = np.array([nm.rsplit("_", 1)[0] for nm in names]); import collections; sc = collections.defaultdict(set)
for p_, c_ in zip(op, oc): sc[p_].add(scene[c_])
nsc = np.array([len(sc[i]) for i in range(len(tP))]); Tr = to_rh(np.asarray(tP)); tsig = np.asarray(tsig)
# deck regions (Rhino): name, x0, x1, ymax, deck z
REG = [("aft deck 7.85", 3.0, 31.0, 9.5, 7.85), ("superstructure aft 13.35 / 16.1 / 18.75", 30.0, 48.0, 9.5, None),
       ("compass deck 22.92 + bridge deck 18.75", 44.0, 70.0, 10.0, 22.92), ("forecastle 17.1 (helideck plane)", 66.0, 98.0, 9.5, None)]
px = 24
rows = []
for nm, x0, x1, ym, hz in REG:
    xs = np.arange(x0, x1, 1 / px * 1.0); ys = np.arange(-ym, ym, 1 / px)
    X, Y = np.meshgrid(xs, ys)
    zs = np.arange(0, 20, 0.03)
    top = np.full(X.size, np.nan)
    P0 = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 27.0)]
    for k in range(0, len(P0), 600):
        P = P0[k:k + 600, None, :] - np.array([0, 0, 1.0]) * zs[None, :, None]
        Pb = torch.tensor(to_ba(P.reshape(-1, 3)), dtype=torch.float32, device=dev)
        with torch.no_grad():
            d = (m.sdf((Pb - T.CENTER.to(dev)) / T.SCALE) * T.SCALE).view(len(P), len(zs)).cpu().numpy()
        j = np.argmax(d <= 0, 1); ok = (d <= 0).any(1)
        top[k:k + 600] = np.where(ok, 27.0 - zs[j], np.nan)
    top = top.reshape(X.shape)
    # colour: height of the top surface, 7..24 m (Rhino) in a hue ramp
    v = np.clip((np.nan_to_num(top, nan=0) - 7.0) / 17.0, 0, 1)
    hsv = np.stack([(1 - v) * 120, np.full_like(v, 200), np.where(np.isnan(top), 40, 230)], -1).astype(np.uint8)
    img = np.ascontiguousarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[::-1])                 # y up = port at the top
    # contour lines every 0.5 m
    for lv in np.arange(7.0, 24.5, 0.5):
        msk = np.ascontiguousarray((np.nan_to_num(top, nan=0) >= lv).astype(np.uint8)[::-1])
        cs, _ = cv2.findContours(msk, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cs, -1, (60, 60, 60) if lv % 1 else (0, 0, 0), 1)
    # ties: precise (sigma <= 0.15), multi-scene white, single-scene grey
    sel = (Tr[:, 0] > x0) & (Tr[:, 0] < x1) & (np.abs(Tr[:, 1]) < ym) & (tsig <= 0.15)
    for (x, y, z), ns in zip(Tr[sel], nsc[sel]):
        u = int((x - x0) * px); w = int((ym - y) * px)
        tz = top[min(max(int((y + ym) * px), 0), X.shape[0] - 1), min(max(int((x - x0) * px), 0), X.shape[1] - 1)]
        col = (255, 255, 255) if ns >= 2 else (150, 150, 150)
        if np.isfinite(tz) and z < tz - 0.3:
            col = (255, 0, 255)                                             # tie well below the run 11 top: lid over it
        cv2.circle(img, (u, w), 1, col, -1)
    for xg in range(int(np.ceil(x0)), int(x1) + 1):
        if xg % 5 == 0:
            cv2.line(img, (int((xg - x0) * px), 0), (int((xg - x0) * px), 8), (255, 255, 255), 1)
            cv2.putText(img, str(xg), (int((xg - x0) * px) + 2, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(img, nm + "  (colour = " + RUN + " top height, contour 0.5 m; dots = ties, magenta = tie > 0.3 m under the top)", (4, img.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    rows.append(img)
W = max(r.shape[1] for r in rows)
out = np.concatenate([np.pad(r, ((0, 6), (0, W - r.shape[1]), (0, 0))) for r in rows], 0)
cv2.imwrite(f"work-rs-data2/usermodel/deck_tops_{RUN}.jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])
print(out.shape)
