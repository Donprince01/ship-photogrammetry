"""Colour render of the user's model by part: usage um_render.py <out.jpg>"""
import sys, numpy as np, torch, cv2
sys.path.insert(0, "work-rs-data2/usermodel"); sys.path.insert(0, ".")
from um_load import load
import tools_mesh_shade as S
V, F, G, names = load()
V = V / 1000.0
cat = np.zeros(len(names), np.int64)
CN = ["Default (decks, superstructure)", "hull A (area 501)", "hull B (area 491)", "hull flat sides", "NORDIC fore hull", "Container ship", "pods / propeller"]
COL = np.array([[190, 190, 190], [80, 120, 230], [240, 150, 40], [120, 200, 230], [90, 190, 90], [220, 60, 60], [170, 80, 200]], np.float32)  # rgb
for i, n in enumerate(names):
    lay, nm, oid = n.split("|")
    if oid in ("70816773-730c-463f-b735-9f92e41f481d", "26369e2b-afd1-408f-9426-a0681e1b7546"): cat[i] = 1
    elif oid in ("f51859e5-c86c-4f99-bd6b-982b16ebd1a7", "eedbaea5-90f0-47d8-84d3-f17756635f43"): cat[i] = 2
    elif lay == "hull": cat[i] = 3
    elif lay.startswith("Layer_01_NORDIC"): cat[i] = 4
    elif lay.startswith("Container_ship"): cat[i] = 5
    elif nm.startswith("block:") or nm.startswith("Solid"): cat[i] = 6
P, N = S.samples(V, F, 16_000_000)
# category per sample: redo the pick to know the face -> sample cat by nearest face is costly; instead sample per category
tiles = []
views = [((50, -160, 4), (50, 0, 4), 40, "starboard side"), ((50, -120, -60), (50, 0, 3), 40, "from below, starboard"),
         ((-45, -60, 25), (25, 0, 6), 35, "stern quarter"), ((150, -60, 30), (75, 0, 8), 35, "bow quarter"),
         ((50, 0.01, 200), (50, 0, 0), 35, "top")]
W, H = 960, 540
DEV = S.DEV
Vt = torch.as_tensor(V, dtype=torch.float32, device=DEV)
parts = []
for c in range(len(CN)):
    Fc = F[np.isin(G, np.flatnonzero(cat == c))]
    if len(Fc):
        a = 0.5 * np.linalg.norm(np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]]), axis=1).sum()
        p, n = S.samples(V, Fc, int(min(6e6, max(2e5, a * 1500))))
        parts.append((c, p, n))
for pos, tgt, lens, label in views:
    R, C = S.look_at(pos, tgt)
    Rt = torch.tensor(R, dtype=torch.float32, device=DEV); Ct = torch.tensor(C, dtype=torch.float32, device=DEV)
    f = lens / 36.0 * W
    allz, alli, alls, allc = [], [], [], []
    light = torch.tensor(R.T @ np.array([-0.55, -0.6, -0.58]), dtype=torch.float32, device=DEV); light /= light.norm()
    for c, p, n in parts:
        X = (p - Ct) @ Rt.T; z = X[:, 2]
        u = (f * X[:, 0] / z.clamp(min=1e-3) + W / 2).long(); v = (f * X[:, 1] / z.clamp(min=1e-3) + H / 2).long()
        ok = (z > 0.5) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        nc = n @ Rt.T
        nn_ = torch.where((nc[:, 2] > 0)[:, None], -n, n)        # face the camera
        sh = 0.3 + 0.7 * (nn_ @ light).clamp(min=0)
        allz.append(z[ok]); alli.append((v * W + u)[ok]); alls.append(sh[ok]); allc.append(torch.full_like(z[ok], c, dtype=torch.long))
    z = torch.cat(allz); idx = torch.cat(alli); sh = torch.cat(alls); cc = torch.cat(allc)
    depth = torch.full((H * W,), float("inf"), device=DEV); depth.scatter_reduce_(0, idx, z, reduce="amin")
    front = z <= depth[idx] + 0.03
    img = torch.ones(H * W, 3, device=DEV)
    colt = torch.tensor(COL / 255.0, device=DEV)
    img[idx[front]] = colt[cc[front]] * sh[front, None]
    im = (img.view(H, W, 3).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1].copy()
    cv2.putText(im, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    tiles.append(im)
leg = np.full((H, W, 3), 255, np.uint8)
for k, (nm, col) in enumerate(zip(CN, COL)):
    cv2.rectangle(leg, (20, 30 + 40 * k), (50, 55 + 40 * k), tuple(int(x) for x in col[::-1]), -1)
    cv2.putText(leg, nm, (60, 50 + 40 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
tiles.append(leg)
rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
cv2.imwrite(sys.argv[1], np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("wrote", sys.argv[1])
