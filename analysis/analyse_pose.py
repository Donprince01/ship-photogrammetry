import numpy as np, torch, csv, collections
import tools_sil_eval as E
torch.cuda.set_per_process_memory_fraction(0.6)
dev = 'cuda'; ba = 'work-rs-data2/control-mesh-ba12'
trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open('work-rs-data2/shipsdf/photo_trust_ba12.txt', encoding="utf-8") if "\t" in l}
hold = set(open('work-rs-data2/shipsdf/holdout.txt', encoding='utf-8').read().split())
cams = [c for c in E.read_cameras(ba) if trust.get(c["name"], 0) <= 0.1]
V, F = E.read_obj('work-rs-data2/shipsdf/run7/sdf_final.obj', False)
F = F[V[F].mean(1)[:, 2] >= 4.7]
P = E.surface_samples(V, F, int(8e6), dev)
R = 12
rows = []
for cam in cams:
    s = E.scale_of(cam, 960)
    depth = E.render_depth(P, cam, s, dev)
    Sb = E.close3(torch.isfinite(depth))
    H, W = Sb.shape
    M = E.load_mask(ba, cam["name"], W, H)
    if M is None or M.sum() < 500: continue
    Mt = torch.as_tensor(M, device=dev).float(); St = Sb.float()
    # IoU for every shift of the model outline up to R px (FFT correlation)
    Hp, Wp = H + 2 * R, W + 2 * R
    fS = torch.fft.rfft2(St, s=(Hp, Wp)); fM = torch.fft.rfft2(Mt, s=(Hp, Wp))
    corr = torch.fft.irfft2(fM * fS.conj(), s=(Hp, Wp))          # corr[dy, dx] = sum M(y+dy, x+dx) S(y, x)
    sh = torch.arange(-R, R + 1, device=dev)
    inter = corr[sh[:, None] % Hp, sh[None, :] % Wp]
    iou = inter / (St.sum() + Mt.sum() - inter)
    k = int(iou.argmax()); dy, dx = k // (2 * R + 1) - R, k % (2 * R + 1) - R
    S0 = Sb.cpu().numpy()
    S1 = np.zeros_like(S0); ys, xs = slice(max(dy, 0), H + min(dy, 0)), slice(max(dx, 0), W + min(dx, 0))
    S1[ys, xs] = S0[max(-dy, 0):H - max(dy, 0), max(-dx, 0):W - max(dx, 0)]
    d0 = E.compare(S0, M, depth.cpu().numpy(), cam["fx"] * s); d1 = E.compare(S1, M, depth.cpu().numpy(), cam["fx"] * s)
    rows.append(dict(name=cam["name"], video=cam["name"].split("_s")[0] if "_s0" in cam["name"] else "photo", hold=cam["name"] in hold,
                     dx=dx, dy=dy, shift=float(np.hypot(dx, dy)), iou0=float(iou[R, R]), iou1=float(iou.max()),
                     e0=float(d0["edge_px"]), e1=float(d1["edge_px"]), m_per_px=float(d0["edge_m"] / max(d0["edge_px"], 1e-6))))
a = lambda k, sel=None: np.array([r[k] for r in rows if sel is None or sel(r)])
print(f"{len(rows)} photos with a clean mask (960 px wide)")
for lab, sel in (("training", lambda r: not r["hold"]), ("held back", lambda r: r["hold"])):
    print(f"  {lab:9s}: outline error median {np.nanmedian(a('e0', sel)):.2f} px -> {np.nanmedian(a('e1', sel)):.2f} px after the best shift; "
          f"shift median {np.median(a('shift', sel)):.1f} px, {np.mean(a('shift', sel) >= 2) * 100:.0f} % of photos need >= 2 px, {np.mean(a('shift', sel) >= 4) * 100:.0f} % >= 4 px")
by = collections.defaultdict(list)
for r in rows: by[r["video"]].append(r)
print("  per video: photos, median shift px, median dx/dy px, outline px before -> after")
for v, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
    if len(rs) < 5: continue
    sx = np.array([r["shift"] for r in rs]); dxs = np.array([r["dx"] for r in rs]); dys = np.array([r["dy"] for r in rs])
    print(f"    {v:14s} {len(rs):3d}  {np.median(sx):4.1f}  {np.median(dxs):+5.1f}/{np.median(dys):+5.1f}   {np.nanmedian([r['e0'] for r in rs]):.2f} -> {np.nanmedian([r['e1'] for r in rs]):.2f}")
with open('work-rs-data2/shipsdf/eval/pose_shift_run7.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
