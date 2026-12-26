"""How bumpy is the trained surface on flat plating? Straight from the networks, no mesh, a few seconds on the processor.

Around checked points that lie on flat plating (a normal was found for them) the network's surface is measured at 12 places on a circle of 6 and one of 15 cm;
the plane through them is taken out, what is left is the height of the bumps of that size (cm, median and 90 % of the places).
usage (PYTHONPATH=.): python analysis/ship_roughness.py <label>=<run folder>[:<model file>] ... [--n 6000]"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "."); sys.path.insert(0, "analysis")
import tools_shipsdf as T, tools_ship_points as SP


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--points", default="work-rs-data2/shipsdf/run36_inputs/ties_run36.npz"); ap.add_argument("--n", type=int, default=6000); ap.add_argument("--threads", type=int, default=4); o = ap.parse_args()
    torch.set_num_threads(o.threads); T.DEV = "cpu"; from ship_views import Net
    z = np.load(o.points); X, n, e = z["X"], z["n"], z["eff"]; k = np.flatnonzero((np.abs(n).sum(1) > 0) & (e < .05)); k = np.random.default_rng(1).permutation(k)[:o.n]; X, n = torch.tensor(X[k]), torch.tensor(n[k]); n = n / n.norm(dim=1, keepdim=True)
    a = torch.where(n[:, 2:].abs() > .9, torch.tensor([[1., 0, 0]]), torch.tensor([[0., 0, 1]])); u = torch.cross(a.expand_as(n), n, dim=1); u = u / u.norm(dim=1, keepdim=True); v = torch.cross(n, u, dim=1); t = torch.arange(12) * (2 * np.pi / 12); print(f"{len(X)} places on flat plating; bumps left after taking out the plane, cm (median, 90 %)")
    boxes = dict(everything=None, port_side=lambda p: p[:, 1] > 7.5, starboard_side=lambda p: p[:, 1] < -7.5, bow=lambda p: p[:, 0] > 75, house=lambda p: (p[:, 0] > 40) & (p[:, 2] > 17)); rows = {b: [] for b in boxes}
    for r in o.runs:
        lab, _, f = r.partition("="); N = Net(f, "cpu", .2); out = []
        with torch.no_grad():
            for rad in (.06, .15):
                P = X[:, None] + rad * (torch.cos(t)[None, :, None] * u[:, None] + torch.sin(t)[None, :, None] * v[:, None]); s = N.sdf(P.reshape(-1, 3)).view(len(X), 12); A = torch.stack([torch.ones(12), torch.cos(t), torch.sin(t)], 1); s = s - s @ torch.linalg.pinv(A).T @ A.T; out.append(s.square().mean(1).sqrt() * 100)
        for b, w in boxes.items(): m = w(X) if w else torch.ones(len(X), dtype=torch.bool); rows[b].append("  |  ".join(f"{q[m].median():4.2f} {torch.quantile(q[m], .9):5.2f}" for q in out))
    print(f"{'':16s}" + "".join(f"{r.partition('=')[0] + '  (6 cm | 15 cm)':34s}" for r in o.runs))
    for b in boxes: print(f"{b:16s}" + "".join(f"{x:34s}" for x in rows[b]))


if __name__ == "__main__": main()
