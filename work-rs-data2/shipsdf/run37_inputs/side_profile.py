"""hull side as each run draws it: |y| where a line square to the ship's side first meets the surface: side_profile.py <label>=<run> ..."""
import sys, numpy as np, torch
sys.path[:0] = ["analysis", "."]; import tools_shipsdf as T; T.DEV = "cpu"; torch.set_num_threads(4)
from ship_views import Net
xs = np.arange(43.8, 60.3, .8); zs = (10.8, 11.6, 12.5, 13.4, 14.3, 15.1); ys = np.arange(9.6, 7.6, -.02)
for a in sys.argv[1:]:
    lab, run = a.split("="); n = Net(run, "cpu", .2)
    for side, nm in ((1, "port"), (-1, "starboard")):
        P = np.array([[x, side * y, z] for z in zs for x in xs for y in ys]); d = n.sdf(torch.tensor(P, dtype=torch.float32)).detach().numpy().reshape(len(zs), len(xs), len(ys)); i = (d <= 0).argmax(2); i0 = np.maximum(i - 1, 0); g = np.take_along_axis
        d0, d1 = g(d, i0[..., None], 2)[..., 0], g(d, i[..., None], 2)[..., 0]; y = ys[i0] - .02 * d0 / np.maximum(d0 - d1, 1e-6); y[(d <= 0).sum(2) == 0] = np.nan
        print(f"{lab} {nm}: |y| in cm - 850 at x =\n  z   " + " ".join(f"{x:5.1f}" for x in xs)); [print(f" {z:4.1f} " + " ".join(f"{(v - 8.5) * 100:5.0f}" for v in r)) for z, r in zip(zs, y)]
