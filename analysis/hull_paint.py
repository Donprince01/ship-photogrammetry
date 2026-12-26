import sys, numpy as np, torch, cv2
import tools_mesh_metrics as M
mesh, out = sys.argv[1], sys.argv[2]
V, F = M.read_obj(mesh, False)
C = np.load(mesh.replace('.obj', '_colors.npy'))
V = torch.as_tensor(V, dtype=torch.float32, device='cuda'); F = torch.as_tensor(F, device='cuda').long()
C = torch.as_tensor(C, dtype=torch.float32, device='cuda')
if C.max() > 1.5: C = C / 255
X0, X1, Z0, Z1, px = 25.0, 65.0, 5.0, 11.5, 0.05
panels = []
for side, sgn in (("port", 1), ("stbd", -1)):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cen = (a + b + c) / 3; nr = torch.cross(b - a, c - a, dim=1); nr = nr / (nr.norm(dim=1, keepdim=True) + 1e-12)
    s = (cen[:, 0] > X0) & (cen[:, 0] < X1) & (cen[:, 2] > Z0) & (cen[:, 2] < Z1) & (cen[:, 1] * sgn > 6.5) & (nr[:, 1] * sgn > 0.6)
    f = F[s]; k = 40
    u, v = torch.rand(len(f), k, device='cuda'), torch.rand(len(f), k, device='cuda')
    fl = u + v > 1; u, v = torch.where(fl, 1 - u, u), torch.where(fl, 1 - v, v)
    w0 = 1 - u - v
    P = w0[..., None] * V[f[:, 0]][:, None] + u[..., None] * V[f[:, 1]][:, None] + v[..., None] * V[f[:, 2]][:, None]
    Q = w0[..., None] * C[f[:, 0]][:, None] + u[..., None] * C[f[:, 1]][:, None] + v[..., None] * C[f[:, 2]][:, None]
    P, Q = P.reshape(-1, 3), Q.reshape(-1, 3)
    x, z, y = P[:, 0] - 45, P[:, 2] - 8, P[:, 1] * sgn
    A = torch.stack([torch.ones_like(x), x, z, x * x, z * z, x * z, x ** 3, x * x * z], 1); w = torch.ones_like(y)
    for _ in range(4):
        cf = torch.linalg.lstsq(A * w[:, None], (y * w)[:, None]).solution[:, 0]; r = y - A @ cf
        sd = 1.4826 * r.abs().median() + 1e-4; w = (r.abs() < 3 * sd).float()
    W, H = int((X1 - X0) / px), int((Z1 - Z0) / px)
    ix = ((P[:, 0] - X0) / px).long().clamp(0, W - 1); iz = (H - 1 - ((P[:, 2] - Z0) / px).long()).clamp(0, H - 1)
    if sgn < 0: ix = W - 1 - ix          # starboard seen from outside: bow to the left
    idx = iz * W + ix
    cnt = torch.bincount(idx, minlength=W * H).float()
    rr = torch.bincount(idx, weights=r, minlength=W * H) / cnt.clamp(min=1)
    col = torch.stack([torch.bincount(idx, weights=Q[:, j], minlength=W * H) for j in range(3)], 1) / cnt.clamp(min=1)[:, None]
    rr = rr.reshape(H, W).cpu().numpy(); col = col.reshape(H, W, 3).cpu().numpy(); empty = (cnt == 0).reshape(H, W).cpu().numpy()
    t = np.clip(rr / 0.25, -1, 1)
    res = np.stack([np.clip(1 + t, 0, 1) * (t <= 0) + (t > 0), 1 - np.abs(t), np.clip(1 - t, 0, 1) * (t >= 0) + (t < 0)], -1)  # RGB: blue in, red out
    res[empty] = 1; col[empty] = 1
    lum = col.mean(-1); m = ~empty & (np.abs(rr) < 0.6)
    hp = lambda g: g - cv2.GaussianBlur(g.astype(np.float32), (0, 0), 20)
    cc = np.corrcoef(hp(np.where(m, lum, lum[m].mean()))[m], hp(np.where(m, rr, 0))[m])[0, 1]
    print(f"{side}: residual rms {np.sqrt((rr[m] ** 2).mean()) * 100:.1f} cm, correlation paint brightness vs bump (fine detail) {cc:+.2f}")
    lab = lambda img, s_: cv2.putText((img * 255).astype(np.uint8)[:, :, ::-1].copy(), s_, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)
    panels += [lab(col, f"{side} paint (vertex colour)"), lab(res, f"{side} bump: red out / blue in, +-25 cm")]
img = np.vstack([cv2.resize(p, (p.shape[1] * 2, p.shape[0] * 2), interpolation=cv2.INTER_NEAREST) for p in panels])
cv2.imwrite(out, img); print("wrote", out, img.shape)
