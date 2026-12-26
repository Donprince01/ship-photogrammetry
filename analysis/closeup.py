"""Close-up shaded renders of a mesh with BA tie points (red) and control points (blue).
usage: PYTHONPATH=. python closeup.py <mesh.obj> <out.jpg> <view> [<view> ...]   view = px,py,pz:tx,ty,tz:lens[:clipx0,clipx1]"""
import sys, numpy as np, torch, cv2
import tools_mesh_shade as S
import tools_shipsdf as T
from tools_sil_eval import read_obj
mesh, out = sys.argv[1], sys.argv[2]
import os; SHOWPTS = os.environ.get("SHOWPTS", "0") == "1"
V, F = read_obj(mesh, False)
F = F[V[F].mean(1)[:, 2] >= 4.7]
P, N = S.samples(V, F, 20_000_000)
names = [c['name'] for c in T.read_cameras('work-rs-data2/control-mesh-ba12')]
tP, tsig, _, _ = T.load_ties('work-rs-data2/control-mesh-ba12', names, [0, -13, 4.6], [104, 13, 40])
cp = np.array(list(T.read_ba_points('work-rs-data2/control-mesh-ba12').values()))
tiles = []
for k, spec in enumerate(sys.argv[3:]):
    parts = spec.split(':')
    pos = tuple(map(float, parts[0].split(','))); tgt = tuple(map(float, parts[1].split(','))); lens = float(parts[2])
    sel = torch.ones(len(P), dtype=torch.bool, device='cuda')
    if len(parts) > 3:                                   # cut away everything with x outside [x0, x1]
        x0, x1 = map(float, parts[3].split(','))
        sel = (P[:, 0] >= x0) & (P[:, 0] <= x1)
    S.VIEWS['tmp'] = (pos, tgt, lens)
    img = cv2.cvtColor(S.render(P[sel], N[sel], 'tmp'), cv2.COLOR_GRAY2BGR)
    R, C = S.look_at(pos, tgt)
    W, H = 960, 540; f = lens / 36.0 * W
    for pts, col, r in (((tP, (0, 0, 255), 1), (cp, (255, 80, 0), 4)) if SHOWPTS else ()):
        X = (pts - C) @ R.T
        ok = X[:, 2] > 0.5
        u = f * X[ok, 0] / X[ok, 2] + W / 2; v = f * X[ok, 1] / X[ok, 2] + H / 2
        for a, b in zip(u, v):
            if 0 <= a < W and 0 <= b < H:
                cv2.circle(img, (int(a), int(b)), r, col, -1)
    cv2.putText(img, spec, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
    tiles.append(img)
rows = [np.hstack(tiles[i:i + 2]) if i + 1 < len(tiles) else np.hstack([tiles[i], np.full_like(tiles[i], 255)]) for i in range(0, len(tiles), 2)]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
print('wrote', out, len(tP), 'ties')
