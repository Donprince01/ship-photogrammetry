"""Where does the outside get into the user's model?  Slices of surfaces (black), reachable outside (light blue), enclosed (grey).
usage: PYTHONPATH=. python work-rs-data2/usermodel/um_leaks.py <out.jpg> [--close 0.2]"""
import sys, json, argparse, numpy as np, torch, cv2
import torch.nn.functional as Fn
sys.path.insert(0, "work-rs-data2/usermodel")
from um_load import load
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--close", type=float, default=0.2); ap.add_argument("--step", type=float, default=0.1)
o = ap.parse_args()
dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.5)
V, F, G, names = load()
app = [i for i, nm in enumerate(names) if nm.split("|")[1].startswith(("block:", "Solid"))]
F = F[~np.isin(G, app)]
Tb = json.load(open("work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json"))
s0, R0, t0 = Tb["s"], np.array(Tb["R"]), np.array(Tb["t"])
Vb = (((V / 1000.0) - t0) / s0) @ R0
st = o.step; org = np.array([2.0, -10.5, 4.0]); top = np.array([102.0, 10.5, 24.5]); n = (np.round((top - org) / st) + 1).astype(int)
tri = Vb[F]; tri = tri[(tri[:, :, 2].max(1) > org[2] - 0.5)]
edge = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
kk = np.clip(np.ceil(edge / (0.4 * st)), 1, 32).astype(int)
surf = torch.zeros(tuple(n), dtype=torch.bool, device=dev); nT = torch.tensor(n, device=dev); orgT = torch.tensor(org, dtype=torch.float32, device=dev)
for k in np.unique(kk):
    i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij"); ok = i + j <= k
    w = torch.tensor(np.c_[(k - i[ok] - j[ok]), i[ok], j[ok]] / k, dtype=torch.float32, device=dev)
    T_ = tri[kk == k]; ch = max(1, 4_000_000 // len(w))
    for c in range(0, len(T_), ch):
        P = torch.einsum("lk,tkd->tld", w, torch.tensor(T_[c:c + ch], dtype=torch.float32, device=dev)).reshape(-1, 3)
        idx = torch.round((P - orgT) / st).long(); idx = idx[((idx >= 0) & (idx < nT)).all(1)]
        surf[idx[:, 0], idx[:, 1], idx[:, 2]] = True
r = int(round(o.close / st))
x = surf.half()[None, None]
for _ in range(r): x = Fn.max_pool3d(x, 3, 1, 1)          # cube dilation (fast; diagnostic only)
barrier = x[0, 0] > 0.5
free = (~barrier).half()[None, None]
out = torch.zeros(tuple(n), dtype=torch.float16, device=dev)
for sl in (np.s_[0, :, :], np.s_[-1, :, :], np.s_[:, 0, :], np.s_[:, -1, :], np.s_[:, :, -1]): out[sl] = 1
x = out[None, None] * free; prev = -1
while True:
    for _ in range(25): x = Fn.max_pool3d(x, 3, 1, 1) * free
    c = int((x > 0.5).sum().item())
    if c == prev: break
    prev = c
outside = x[0, 0] > 0.5
print(f"close {o.close}: enclosed {int((~outside).sum()) * st ** 3:.0f} m3")
S, B, O = surf.cpu().numpy(), barrier.cpu().numpy(), outside.cpu().numpy()
def img(sl, title):
    a = np.full(S[sl].shape + (3,), (90, 90, 90), np.uint8)         # enclosed: grey
    a[O[sl]] = (250, 220, 170)                                       # outside: light blue
    a[B[sl] & ~S[sl]] = (180, 180, 180)
    a[S[sl]] = (0, 0, 0)
    a = np.ascontiguousarray(np.transpose(a, (1, 0, 2))[::-1])       # first axis -> image x, second -> up
    a = cv2.resize(a, None, fx=2 if a.shape[1] < 600 else 1, fy=2 if a.shape[1] < 600 else 1, interpolation=cv2.INTER_NEAREST)
    cv2.putText(a, title, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    return a
iy = lambda y: int(round((y - org[1]) / st)); iz = lambda z: int(round((z - org[2]) / st)); ix = lambda x_: int(round((x_ - org[0]) / st))
pan = [img(np.s_[:, iy(y), :], f"side slice y {y} (BA): black your surfaces, blue reachable outside, dark grey enclosed") for y in (0.0, 4.0, 7.0)]
pan += [img(np.s_[:, :, iz(z)], f"plan slice z {z} (BA)") for z in (9.0, 12.0, 15.0)]
W = max(p.shape[1] for p in pan)
pan = [np.pad(p, ((0, 6), (0, W - p.shape[1]), (0, 0)), constant_values=255) for p in pan]
cv2.imwrite(o.out, np.vstack(pan), [cv2.IMWRITE_JPEG_QUALITY, 90]); print("wrote", o.out)
