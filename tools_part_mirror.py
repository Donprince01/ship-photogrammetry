"""Are two parts mirror images, and about which plane? (26 Dec 2026)  The starboard part's mesh, flipped over the ship's centreline, is laid on the port one (closest points,
the best 70 % count); the result is the small move and turn left over. tools_shipsdf_object_next.py --mirror uses it to train one shape from the photos of both sides.
usage (PYTHONPATH=.): python tools_part_mirror.py <port object>:<tag> <starboard object>:<tag> [--box x0,x1,y0,y1,z0,z1 (port side)] [--threads 24] [--out mirror.json]"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch

OBJ = Path("work-rs-data2/objects")


def load(p):
    b = open(p, "rb").read(); i = b.index(b"\nf ") + 1; V = np.array(b[:i].replace(b"v ", b" ").split(), np.float32).reshape(-1, 3); f = b[i:].split(b"\nf "); f[0] = f[0][2:]
    s = b" ".join(f); assert b"/" not in s[:200]; return V, np.array(s.split(), np.int64).reshape(-1, 3) - 1


def sample(V, F, n, box, rng):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]; m = (a + b + c) / 3; k = ((m >= box[:, 0]) & (m <= box[:, 1])).all(1); a, b, c = a[k], b[k], c[k]; N = np.cross(b - a, c - a); A = np.linalg.norm(N, axis=1); i = rng.choice(len(A), n, p=A / A.sum())
    r = np.sqrt(rng.random((n, 1))); s = rng.random((n, 1)); return torch.as_tensor((a[i] * (1 - r) + b[i] * r * (1 - s) + c[i] * r * s).astype(np.float32)), torch.as_tensor((N[i] / A[i, None]).astype(np.float32))


def nearest(P, Q, chunk=2000):
    d, j = zip(*[torch.cdist(p, Q).min(1) for p in P.split(chunk)]); return torch.cat(d), torch.cat(j)


def rot(w):
    a = float(np.linalg.norm(w)); k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / max(a, 1e-12); return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("port"); p.add_argument("stbd"); p.add_argument("--box", default=""); p.add_argument("--threads", type=int, default=24); p.add_argument("--n", type=int, default=30000); p.add_argument("--out", default=""); p.add_argument("--keep", type=float, default=.7); o = p.parse_args(); torch.set_num_threads(o.threads); t0 = time.time()
    (a, ta), (b, tb) = o.port.split(":"), o.stbd.split(":"); J = json.load(open(OBJ / a / "object.json")); box = np.array([float(v) for v in o.box.split(",")] if o.box else J["box"], float).reshape(3, 2); rng = np.random.default_rng(0); wide = box + np.array([-.3, .3]); flip = np.diag([1., -1., 1.])
    Q, NQ = sample(*load(OBJ / a / ta / "object_mesh.obj"), o.n, box, rng); V, F = load(OBJ / b / tb / "object_mesh.obj"); V[:, 1] *= -1; P0, NP0 = sample(V, F[:, [0, 2, 1]], o.n, wide, rng); print(f"{time.strftime('%H:%M:%S')} loaded ({time.time() - t0:.0f} s)", flush=True)
    c = Q.mean(0).numpy().astype(float); R, t = np.eye(3), np.zeros(3)                                                         # x_port = R (x_flipped - c) + c + t
    for it in range(30):
        P = torch.as_tensor(((P0.numpy() - c) @ R.T + c + t).astype(np.float32)); NP = torch.as_tensor((NP0.numpy() @ R.T).astype(np.float32)); d, j = nearest(P, Q); ok = (NP * NQ[j]).sum(1) > .3; d2 = torch.where(ok, d, torch.full_like(d, 9.)); lim = max(.02, float(torch.quantile(d2, o.keep * float(ok.float().mean())))); k = (d2 < lim).numpy()
        if it in (0, 29): print(f"round {it:2d}: closest distance, all {100 * float(d.median()):.1f} cm median, the best {100 * o.keep:.0f} % {100 * float(d2[torch.as_tensor(k)].median()):.1f} cm, 90 % of them {100 * float(torch.quantile(d2[torch.as_tensor(k)], .9)):.1f} cm; move {np.round(100 * t, 1)} cm, turn {np.round(np.degrees([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2, 2)} deg", flush=True)
        x, n, y = P.numpy()[k].astype(float), NQ[j].numpy()[k].astype(float), Q[j].numpy()[k].astype(float); A = np.concatenate([np.cross(x - c, n), n], 1); r = ((y - x) * n).sum(1); w = 1 / (1 + (r / .03) ** 2); H = (A * w[:, None]).T @ A + np.diag([len(x) * 1e-3] * 3 + [len(x) * 1e-4] * 3); q = np.linalg.solve(H, (A * w[:, None]).T @ r); dR = rot(q[:3]); R = dR @ R; t = dR @ t + q[3:]
    M = R @ flip; T = c + t - R @ c                                                                                            # x_port = M x_stbd + T
    print("starboard to port: y at the ship's middle here %.3f m" % (T[1] / 2)); f = Path(o.out) if o.out else OBJ / a / f"mirror_{b}.json"; json.dump(dict(other=b, M=M.tolist(), T=T.tolist(), from_=[o.port, o.stbd]), open(f, "w"), indent=1); print("wrote", f, f"({time.time() - t0:.0f} s)")
