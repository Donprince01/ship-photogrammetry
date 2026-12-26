import sys, numpy as np, torch
sys.path.insert(0, 'C:/Projects/Turva-Photogrammetry')
import tools_shipsdf as T
ba = 'C:/Projects/Turva-Photogrammetry/work-rs-data2/control-mesh-ba12'
ck = torch.load('C:/Projects/Turva-Photogrammetry/work-rs-data2/shipsdf/run3_it4000/model.pt', weights_only=False)
tP, tsig, op, oc = T.load_ties(ba, ck['names'], ck['box_lo'], ck['box_hi'])
pts = T.read_ba_points(ba)
H = np.array([pts[f'point {i}'] for i in [2, 23, 44, 45, 46, 47, 48, 49, 50, 51, 52] if f'point {i}' in pts])
m = H.mean(0); U, S, Vt = np.linalg.svd(H - m); n = Vt[-1] * np.sign(Vt[-1][2])
d = (tP - m) @ n
sel = (tP[:, 0] > 80) & (tP[:, 0] < 95) & (np.abs(tP[:, 1]) < 6) & (np.abs(d) < 3)
print('ties over the helideck (x 80-95, |y|<6, within 3 m of the deck plane):', sel.sum())
dd = d[sel]; ss = tsig[sel]
print('height above deck plane (cm) p5/25/50/75/95:', (np.percentile(dd, [5, 25, 50, 75, 95]) * 100).round(0))
print('depth sigma (cm) p10/50/90:', (np.percentile(ss, [10, 50, 90]) * 100).round(0))
for lo, hi in [(-3, -1), (-1, -0.3), (-0.3, -0.1), (-0.1, 0.1), (0.1, 0.3), (0.3, 1), (1, 3)]:
    k = (dd >= lo) & (dd < hi)
    print(f'  {lo:+.1f}..{hi:+.1f} m: {k.sum():5d} ties, median sigma {np.median(ss[k]) * 100 if k.any() else 0:.0f} cm')
# model surface height over the deck: sample sdf along vertical lines
model = T.ShipSDF(ck['n_img'], ck['box_lo'], ck['box_hi']).cuda(); model.load_state_dict(ck['model']); model.eval()
xs, ys = np.meshgrid(np.arange(80, 95, 0.5), np.arange(-6, 6.01, 0.5))
zs = np.arange(m[2] - 3, m[2] + 3, 0.02)
P = np.stack(np.broadcast_arrays(xs[..., None], ys[..., None], zs[None, None]), -1).reshape(-1, 3)
with torch.no_grad():
    s = torch.cat([model.sdf((torch.tensor(P[k:k + 200000], dtype=torch.float32).cuda() - T.CENTER.cuda()) / T.SCALE) for k in range(0, len(P), 200000)]).cpu().numpy()
s = s.reshape(xs.shape + (len(zs),))
top = np.full(xs.shape, np.nan)
for i in range(xs.shape[0]):
    for j in range(xs.shape[1]):
        inside = np.nonzero(s[i, j] < 0)[0]
        if len(inside): top[i, j] = zs[inside.max()]
h = top - (m[2] + (-(n[0] * (xs - m[0]) + n[1] * (ys - m[1])) / n[2]))
print('model deck top relative to the control-point plane (cm): p5/25/50/75/95', (np.nanpercentile(h, [5, 25, 50, 75, 95]) * 100).round(0), ' no surface:', np.isnan(h).mean().round(3))
np.set_printoptions(linewidth=250)
print((np.round(h[::2, ::2] * 10)).astype(int) if not np.isnan(h).any() else np.round(h[::2, ::2] * 10))
