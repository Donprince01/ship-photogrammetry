import sys, numpy as np, torch
import tools_shipsdf as T, tools_mesh_metrics as M
ck = torch.load('work-rs-data2/shipsdf/run7_it8000/model.pt', weights_only=False, map_location='cpu')
P, sig, op, oc = T.load_ties('work-rs-data2/control-mesh-ba12', ck['names'], ck['box_lo'], ck['box_hi'])
P = torch.as_tensor(P, dtype=torch.float32).cuda(); sig = torch.as_tensor(sig, dtype=torch.float32).cuda()
nobs = torch.bincount(torch.as_tensor(op).long().cuda(), minlength=len(P))
V, F = M.read_obj(sys.argv[1], False)
S, N = M.samples(V, F, 20_000_000)
for side, sgn in (("port", 1), ("stbd", -1)):
    sel = (S[:, 0] > 35) & (S[:, 0] < 55) & (S[:, 2] > 6) & (S[:, 2] < 10) & (S[:, 1] * sgn > 7) & (N[:, 1] * sgn > 0.7)
    X = S[sel]
    fitA = lambda x, z: torch.stack([torch.ones_like(x), x, z, x * x, z * z, x * z], 1)
    x, z, y = X[:, 0] - 45, X[:, 2] - 8, X[:, 1] * sgn; A = fitA(x, z); w = torch.ones_like(y)
    for _ in range(4):
        c = torch.linalg.lstsq(A * w[:, None], (y * w)[:, None]).solution[:, 0]; r = y - A @ c
        s = 1.4826 * r.abs().median() + 1e-4; w = (r.abs() < 3 * s).float()
    t = (P[:, 0] > 35) & (P[:, 0] < 55) & (P[:, 2] > 6) & (P[:, 2] < 10) & (P[:, 1] * sgn > 7) & (P[:, 1] * sgn < 11)
    tx, tz, ty = P[t, 0] - 45, P[t, 2] - 8, P[t, 1] * sgn
    tr = ty - fitA(tx, tz) @ c
    ok = tr.abs() < 1.0
    print(f"{side}: {int(t.sum())} ties on the hull side ({int(ok.sum())} within 1 m), depth sigma median {sig[t].median()*100:.0f} cm, photos per tie median {nobs[t].float().median():.0f}")
    print(f"   tie offset from the mesh's smooth fit: median {tr[ok].median()*100:+.1f} cm, spread (MAD) {1.4826*(tr[ok]-tr[ok].median()).abs().median()*100:.1f} cm")
    xi = ((x + 10) // 2).long().clamp(0, 9); zi = ((z + 2) // 1).long().clamp(0, 3); b = xi * 4 + zi
    okm = w > 0
    mcell = torch.bincount(b[okm], weights=r[okm], minlength=40) / torch.bincount(b[okm], minlength=40).float().clamp(min=1)
    txi = ((tx + 10) // 2).long().clamp(0, 9); tzi = ((tz + 2) // 1).long().clamp(0, 3); tb = (txi * 4 + tzi)[ok]
    tcnt = torch.bincount(tb, minlength=40).float()
    tcell = torch.zeros(40, device='cuda')
    for k in range(40):
        if tcnt[k] >= 5: tcell[k] = tr[ok][tb == k].median()
    have = tcnt >= 5
    cc = np.corrcoef(mcell[have].cpu().numpy(), tcell[have].cpu().numpy())[0, 1]
    print(f"   cells with >=5 ties: {int(have.sum())}/40; correlation mesh swell vs tie offset per cell {cc:+.2f}")
    print("   per cell (mesh/ties cm), rows z 9.5..6.5, cols x 36..54:")
    for zz in (3, 2, 1, 0):
        print("   " + " ".join(f"{mcell[xx*4+zz].item()*100:4.0f}/" + (f"{tcell[xx*4+zz].item()*100:<4.0f}" if have[xx*4+zz] else "  . ") for xx in range(10)))
