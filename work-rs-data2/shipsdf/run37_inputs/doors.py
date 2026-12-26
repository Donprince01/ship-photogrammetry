"""side doors: how far the checked points stand off run <run>'s surface, per 0.5 m tile seen from the side: doors.py <out.jpg> <run mesh npz> [<label>=<mesh npz> ...]"""
import sys, numpy as np, cv2
sys.path.insert(0, "analysis"); import tools_shipsdf as T; T.DEV = "cpu"; import torch; torch.set_num_threads(3)
from ship_views import Net
b = np.load("work-rs-data2/ship-points/dense3/points.npz"); X = b["X"]; runs = [a.split("=") for a in sys.argv[2:]]; rows = []
for side in (1, -1):
    k = (X[:, 0] > 44.5) & (X[:, 0] < 66.5) & (X[:, 2] > 9.5) & (X[:, 2] < 16.6) & (X[:, 1] * side > 7.6) & (X[:, 1] * side < 10); P = X[k]; row = []
    for lab, run in runs:
        d = Net(run, "cpu", .2).sdf(torch.tensor(P, dtype=torch.float32)).detach().numpy().ravel(); im = np.full((71 * 5, 220 * 5, 3), 255, np.uint8); ix = ((P[:, 0] - 44.5) / .1).astype(int); iz = ((16.6 - P[:, 2]) / .1).astype(int)
        S = np.full((71, 220), np.nan)
        o = np.lexsort((d, iz * 1000 + ix)); key = (iz * 1000 + ix)[o]; st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]); en = np.r_[st[1:], len(o)]
        for s, e in zip(st, en): c = o[s:e]; S[min(iz[c[0]], 70), min(ix[c[0]], 219)] = np.median(d[c])
        v = np.clip(S / .3, -1, 1); col = np.full((*S.shape, 3), 255, np.uint8); ok = np.isfinite(S); pos = np.clip(v, 0, 1); neg = np.clip(-v, 0, 1); c3 = np.stack([200 * (1 - pos), 200 * (1 - np.abs(np.nan_to_num(v))), 200 * (1 - neg)], -1); c3[..., 2] += 55 * pos; c3[..., 0] += 55 * neg; col[ok] = np.clip(c3[ok], 0, 255)
        if side == 1: col = col
        im = cv2.resize(col, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST); cv2.putText(im, f"{'port' if side > 0 else 'starboard'}: points against {lab} (red = {30} cm outside, blue = inside)", (8, 18), 0, .5, (0, 0, 0), 1, cv2.LINE_AA)
        for x in range(45, 67, 3): cv2.putText(im, str(x), (int((x - 44.5) * 50), im.shape[0] - 4), 0, .4, (0, 0, 0), 1, cv2.LINE_AA)
        row.append(im); inn = (P[:, 0] > 46) & (P[:, 0] < 55) & (P[:, 2] > 11) & (P[:, 2] < 15); print(f"{'port' if side > 0 else 'starboard'} {lab}: {k.sum()} points; on the door panel (x 46-55, z 11-15) {inn.sum()}: median {np.median(d[inn]) * 100:+.1f} cm, 25-75 % {np.round(np.quantile(d[inn], [.25, .75]) * 100, 1)}")
    rows.append(np.concatenate(row, 1))
cv2.imwrite(sys.argv[1], np.concatenate(rows, 0))
