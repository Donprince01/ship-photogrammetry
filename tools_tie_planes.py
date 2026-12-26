"""Surface points for the ship run from the measured details of the ship-wide camera solve (tools_ship_ba.py), 2026-12-25.

Single details are noisy: most were matched between similar viewpoints and are vague in depth (hull plating: half of them more than 6 cm off
the local plane). Two things turn them into good surface points:
  - every detail gets its full error ellipsoid from its own views (only photos the run uses; 1 px per view), so its error ACROSS the surface is
    known: a deck detail seen from the side is vague along the deck, but sharp in height;
  - where the neighbours within --radius lie on one flat patch, the detail is moved onto the weighted, robust plane through them. The error of
    the plane plus the camera error (--cam) is what the point is good for. Details elsewhere (edges, thin parts) stay where they are, with
    their own error in the worst direction.
Every --holdout-th detail is left out everywhere, to check the finished run against.

out.npz: X (points), eff (m, error across the surface), n (plane normal, 0 = none), k (neighbours used), hold_X, hold_eff, hold_n
usage (PYTHONPATH=.): python tools_tie_planes.py <solve>.npz <solve>_points.npz <out.npz> [--trust file] [--radius 0.6] [--holdout 20]"""
import argparse

import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("solve"); ap.add_argument("points"); ap.add_argument("out"); ap.add_argument("--trust"); ap.add_argument("--radius", type=float, default=0.6); ap.add_argument("--holdout", type=int, default=20)
ap.add_argument("--cam", type=float, default=0.02, help="m: camera error between shots, not averaged away"); ap.add_argument("--max-eff", type=float, default=0.25); ap.add_argument("--dev", default="cuda"); ap.add_argument("--batch", type=int, default=3000); o = ap.parse_args(); D_ = o.dev; torch.set_num_threads(3)
z = np.load(o.points); z = {k: z[k] for k in z.files}; q = np.load(o.solve); q = {k: q[k] for k in ("names", "R", "C", "f", "c")}; names = [str(n) for n in q["names"]]
if "names" in z: ix = {n: i for i, n in enumerate(names)}; z["oc"] = np.array([ix[str(n)] for n in z["names"]])[z["oc"]]          # points of tools_ship_points.py have their own photo list
trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open(o.trust, encoding="utf-8") if "\t" in l} if o.trust else {}; good = np.array([trust.get(n, 0) <= 0.6 for n in names])
use = good[z["oc"]]; op, oc, uv = z["op"][use], z["oc"][use], z["ouv"][use].astype(np.float64); X = z["X"].astype(np.float64).copy(); n = len(X); R, C, f, c = q["R"][oc], q["C"][oc], q["f"][oc], q["c"][oc]
for it in range(5):                                       # each detail again from the photos in use (robust, 1 px)
    Y = np.einsum("nij,nj->ni", R, X[op] - C); r = f * Y[:, :2] / Y[:, 2:3] + c - uv; w = 1 / (1 + (r ** 2).sum(1) / 4)
    J = np.zeros((len(op), 2, 3)); J[:, 0, 0] = f[:, 0] / Y[:, 2]; J[:, 0, 2] = -f[:, 0] * Y[:, 0] / Y[:, 2] ** 2; J[:, 1, 1] = f[:, 1] / Y[:, 2]; J[:, 1, 2] = -f[:, 1] * Y[:, 1] / Y[:, 2] ** 2; J = J @ R
    H = np.zeros((n, 3, 3)); np.add.at(H, op, np.einsum("nki,nkj,n->nij", J, J, w)); g = np.zeros((n, 3)); np.add.at(g, op, np.einsum("nki,nk,n->ni", J, r, w)); Hi = np.linalg.inv(H + np.eye(3) * 1.0); dX = -np.einsum("nij,nj->ni", Hi, g); X += np.clip(dX, -0.1, 0.1)
views = np.bincount(op, minlength=n); S = Hi; worst = np.sqrt(np.linalg.eigvalsh(S)[:, -1]); ok = views >= 3; mv = np.linalg.norm(X - z["X"], axis=1)
print(f"{n} details, {int(ok.sum())} still have 3 or more views in the {int(good.sum())} photos in use; moved {100 * np.median(mv[ok]):.1f} cm (median) by that")
hold = ok & (np.arange(n) % o.holdout == 0) if o.holdout else np.zeros(n, bool); T = np.flatnonzero(ok & ~hold); Xt = torch.tensor(X[T], device=D_); St = torch.tensor(S[T], device=D_); Et = torch.tensor(worst[T] ** 2, device=D_)


def planes(Q0, skip):                                     # robust weighted plane through the neighbours of each query point
    m_, n_, se_, k_, sp_ = [], [], [], [], []
    for a in range(0, len(Q0), o.batch):
        q0 = Q0[a:a + o.batch]; v, i = torch.cdist(q0, Xt).topk(49 + skip, 1, largest=False); v, i = v[:, skip:], i[:, skip:]; P = Xt[i]; w0 = (v < o.radius).double(); Sp = St[i]; w = w0 / (Et[i] + 0.03 ** 2)
        for it in range(8):
            s = w.sum(1).clamp(min=1e-9)[:, None]; m = (P * w[..., None]).sum(1) / s; Q = P - m[:, None]; e, U = torch.linalg.eigh((Q * w[..., None]).transpose(1, 2) @ Q); nr = U[:, :, 0]; r = (Q * nr[:, None]).sum(-1)
            var = 1.3 ** 2 * torch.einsum("bi,bkij,bj->bk", nr, Sp, nr) + 0.03 ** 2; w = w0 / var / (1 + r ** 2 / var / 4)
        inl = w0 * (r ** 2 < 6.25 * var); m_.append(m); n_.append(nr); k_.append(inl.sum(1)); se_.append((1 / w.sum(1).clamp(min=1e-9)).sqrt())
        sp_.append((e[:, 1] / w.sum(1).clamp(min=1e-9)).clamp(min=0).sqrt() * (inl.sum(1) / w0.sum(1).clamp(min=1) > 0.6))      # spread of the patch in its narrow direction; 0 when many neighbours are off the plane
    return [torch.cat(a) for a in (m_, n_, se_, k_, sp_)]


def across(nr, S_):
    return torch.einsum("bi,bij,bj->b", nr, S_, nr).clamp(min=0).sqrt()


m, nr, se, k, sp = planes(Xt, 1); r = ((Xt - m) * nr).sum(1); own = across(nr, St); flat = (k >= 8) & (sp > 0.12) & (se < 0.05) & (r.abs() < 2.5 * (0.04 + 1.3 * own))
P = torch.where(flat[:, None], Xt - r[:, None] * nr, Xt); eff = torch.where(flat, (se ** 2 + o.cam ** 2).sqrt(), 0.04 + 1.3 * Et.sqrt()); nr = torch.where(flat[:, None], nr, torch.zeros_like(nr)); keep = eff < o.max_eff
print(f"training: {len(T)} details; {int(flat.sum())} moved onto the flat patch around them (good to {100 * float(eff[flat].median()):.1f} cm median; moved {100 * float(r[flat].abs().median()):.1f} cm median), {int((~flat & keep).sum())} kept as single points, {int((~keep).sum())} too vague and left out")
h = np.flatnonzero(hold); Hx = torch.tensor(X[h], device=D_); mh, nh, seh, kh, sph = planes(Hx, 0); Hs = torch.tensor(S[h], device=D_); e_h = 0.04 + 1.3 * across(nh, Hs); nh = torch.where(((kh >= 8) & (sph > 0.12) & (seh < 0.05))[:, None], nh, torch.zeros_like(nh)); rh = ((Hx - mh) * nh).sum(1); g = (nh.abs().sum(1) > 0) & (rh.abs() < 0.5)
print(f"held back for checking: {len(h)}; {int(g.sum())} of them beside a flat patch, {100 * float(rh[g].abs().median()):.1f} cm off it (median), signed median {100 * float(rh[g].median()):+.1f} cm; the ones good to 6 cm: {100 * float(rh[g & (e_h < .06)].abs().median()):.1f} cm ({int((g & (e_h < .06)).sum())})")
np.savez_compressed(o.out, X=P[keep].float().cpu(), eff=eff[keep].float().cpu(), n=nr[keep].float().cpu(), k=k[keep].cpu(), hold_X=Hx.float().cpu(), hold_eff=e_h.float().cpu(), hold_n=nh.float().cpu())
