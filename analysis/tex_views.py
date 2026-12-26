"""Pictures of a photo-textured model straight from the files that go to Rhino (<run>/rhino/<prefix>_p<k>.bin + <run>/tex/<prefix>_p<k>.jpg),
drawn on the processor: tex_views.py <out.jpg> <run>:<prefix> [<run>:<prefix> ...] [--views port,stbd,top,aftport,aftstbd,fwdport,fwdstbd] [--w 1500]
A view can also be x,y,z of the target : x,y,z of the eye : width in m : height in m (metres, Rhino frame)."""
import argparse, sys
from pathlib import Path
import cv2, numpy as np, torch

VIEWS = {"port": ((48, 0, 15), (48, 400, 15), 100, 27), "stbd": ((48, 0, 15), (48, -400, 15), 100, 27), "top": ((48, 0, 15), (48, -.5, 400), 100, 21),
         "aftport": ((20, 0, 11), (-40, 45, 45), 50, 26), "aftstbd": ((20, 0, 11), (-40, -45, 45), 50, 26), "fwdport": ((66, 0, 18), (115, 40, 45), 36, 20), "fwdstbd": ((66, 0, 18), (115, -40, 45), 36, 20)}


def load(run, prefix):
    P = []
    for b in sorted((Path(run) / "rhino").glob(prefix + "_p*.bin"), key=lambda p: int(p.stem.rsplit("_p", 1)[1])):
        a = np.fromfile(b, np.uint8); nv, nf = np.frombuffer(a[:8].tobytes(), np.int32); f = np.frombuffer(a[8:8 + nv * 32].tobytes(), np.float32); F = np.frombuffer(a[8 + nv * 32:].tobytes(), np.int32).reshape(-1, 3)
        im = cv2.imdecode(np.fromfile(str(Path(run) / "tex" / (b.stem + ".jpg")), np.uint8), 1); P.append((torch.tensor(f[:3 * nv].reshape(-1, 3) / 1000), torch.tensor(f[3 * nv:5 * nv].reshape(-1, 2).copy()), torch.tensor(F.astype(np.int64)), torch.tensor(im)))
    if not P: raise SystemExit(f'no files {run}/rhino/{prefix}_p*.bin')
    return P


def draw(P, target, eye, w_m, h_m, W, over=3.0, most=16_000_000):
    f = np.subtract(target, eye).astype(float); d = np.linalg.norm(f); f /= d; up = np.array([0, 0, 1.]) if abs(f[2]) < .98 else np.array([0, 1., 0]); r = np.cross(f, up); r /= np.linalg.norm(r); R = torch.tensor(np.stack([r, np.cross(f, r), f]), dtype=torch.float32); H = int(W * h_m / w_m); k = W / w_m * d; e = torch.tensor(np.asarray(eye, np.float32))
    D = torch.full((W * H,), float("inf")); C = torch.full((W * H, 3), 255, dtype=torch.uint8)
    for V, UV, F, im in P:
        q = (V - e) @ R.T; z = q[:, 2].clamp(min=.1); u, v = k * q[:, 0] / z + W / 2, k * q[:, 1] / z + H / 2; a, b, c = F.T; hi = lambda s: torch.maximum(torch.maximum(s[a], s[b]), s[c]); lo = lambda s: torch.minimum(torch.minimum(s[a], s[b]), s[c])
        i = torch.nonzero((q[a, 2] > .3) & (hi(u) > 0) & (lo(u) < W) & (hi(v) > 0) & (lo(v) < H))[:, 0]; a, b, c = a[i], b[i], c[i]; ar = .5 * ((u[b] - u[a]) * (v[c] - v[a]) - (u[c] - u[a]) * (v[b] - v[a])).abs().clamp(max=2. * W * H); n = (ar * over).ceil().long() + 1; tot = int(n.sum()); n = (n * (most / tot)).ceil().long() if tot > most else n
        j = torch.repeat_interleave(torch.arange(len(i)), n); r1, r2 = torch.rand(len(j)), torch.rand(len(j)); s = r1 + r2 > 1; r1, r2 = torch.where(s, 1 - r1, r1)[:, None], torch.where(s, 1 - r2, r2)[:, None]; mix = lambda A: A[a[j]] * (1 - r1 - r2) + A[b[j]] * r1 + A[c[j]] * r2
        p = mix(q); x, y = (k * p[:, 0] / p[:, 2] + W / 2).floor().long(), (k * p[:, 1] / p[:, 2] + H / 2).floor().long(); g = (x >= 0) & (x < W) & (y >= 0) & (y < H); ix = (y * W + x)[g]; zz = p[g, 2]; D0 = D.scatter_reduce(0, ix, zz, "amin"); w = zz <= D0[ix]; t = mix(UV)[g][w]
        C[ix[w]] = im[((1 - t[:, 1]) * im.shape[0]).long().clamp(0, im.shape[0] - 1), (t[:, 0] * im.shape[1]).long().clamp(0, im.shape[1] - 1)]; D = D0
    I = C.view(H, W, 3).numpy(); h = ~np.isfinite(D.view(H, W).numpy()); m = cv2.medianBlur(I, 3); I[h] = m[h]; return I


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("models", nargs="+"); ap.add_argument("--views", default="port,stbd,top"); ap.add_argument("--w", type=int, default=1500); ap.add_argument("--threads", type=int, default=3); ap.add_argument("--cols", type=int, default=1); o = ap.parse_args(); torch.set_num_threads(o.threads); torch.manual_seed(0); M = [(m, load(*m.rsplit(":", 1))) for m in o.models]; T = []
    for s in o.views.split(";" if ":" in o.views else ","):
        v = VIEWS.get(s) or (lambda q: ([float(x) for x in q[0].split(",")], [float(x) for x in q[1].split(",")], float(q[2]), float(q[3])))(s.split(":"))
        for m, P in M:
            I = draw(P, *v, o.w); cv2.putText(I, (m.rsplit(":", 1)[1] + "  " + s)[:90], (6, 16), 0, .45, (0, 0, 255), 1, cv2.LINE_AA); T.append(I)
    rows = [T[i:i + o.cols] for i in range(0, len(T), o.cols)]; rows = [np.hstack([t if t.shape[0] == max(x.shape[0] for x in r) else np.vstack([t, np.full((max(x.shape[0] for x in r) - t.shape[0], t.shape[1], 3), 255, np.uint8)]) for t in r]) for r in rows]; w = max(r.shape[1] for r in rows)
    cv2.imencode(".jpg", np.vstack([np.hstack([r, np.full((r.shape[0], w - r.shape[1], 3), 255, np.uint8)]) for r in rows]), [1, 90])[1].tofile(o.out); print("wrote", o.out)
