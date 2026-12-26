import sys, csv, cv2, numpy as np, torch
sys.path.insert(0, 'C:/Projects/Turva-Photogrammetry')
import tools_sil_eval as E
ba, mesh, yup, names_file, out = sys.argv[1], sys.argv[2], sys.argv[3] == '1', sys.argv[4], sys.argv[5]
names = open(names_file, encoding='utf-8').read().split()[:int(sys.argv[6]) if len(sys.argv) > 6 else 8]
cams = {c['name']: c for c in E.read_cameras(ba)}
V, F = E.read_obj(mesh, yup); F = F[V[F].mean(1)[:, 2] >= 4.7]
P = E.surface_samples(V, F, 12_000_000, 'cuda')
tiles = []
for n in names:
    c = cams[n]; s = E.scale_of(c, 960); d = E.render_depth(P, c, s, 'cuda'); Sm = E.close3(torch.isfinite(d)).cpu().numpy()
    M = E.load_mask(ba, n, Sm.shape[1], Sm.shape[0]); im = cv2.imdecode(np.fromfile(ba + '/dense/images/' + n, np.uint8), 1); im = cv2.resize(im, (Sm.shape[1], Sm.shape[0]))
    ov = (im * 0.5).astype(np.uint8); ov[Sm & ~M] = (0, 0, 255); ov[M & ~Sm] = (0, 255, 0)
    t = cv2.resize(ov, (560, 315)); cv2.putText(t, n[:40], (5, 16), 0, 0.45, (0, 255, 255), 1); tiles.append(t)
while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
