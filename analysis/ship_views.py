"""Photo next to the models, seen by the same camera, per area of the ship  (25 Dec 2026)

One row per photo: the photo cut to the area, then every model shaded from that photo's camera and cut to the same pixels. The photos
are chosen by themselves: many matched points of the area in sight, high resolution, shots and directions that differ.

usage (PYTHONPATH=.): python analysis/ship_views.py <out.jpg> <label>=<mesh.obj>[@run31] [...] --areas lifeboat_bay,port_slot [--n 2] [--w 460] [--dev cpu] [--names photo,photo]
A run folder (or <folder>:<model file>) instead of a mesh = drawn straight from the network, every pixel's line of sight followed to its surface (use the card).
@run31 = the mesh stands in run31's camera frame and is drawn with run31's camera of that photo."""
import argparse, sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools_ship_points as SP  # noqa: E402
from tools_sil_eval import read_obj  # noqa: E402


def shade(V, F, N, c, win, W, H, dev, over=2.5, most=60_000_000):
    """V (n,3), F (m,3), N (m,3) on the device; win = u0, v0, u1, v1 in photo pixels; returns an 8-bit grey picture"""
    R, t = torch.tensor(np.asarray(c["R"], np.float32), device=dev), torch.tensor(np.asarray(c["t"], np.float32), device=dev); q = V @ R.T + t; z = q[:, 2]; sx, sy = W / (win[2] - win[0]), H / (win[3] - win[1]); zc = z.clamp(min=1e-3); u, v = (c["fx"] * q[:, 0] / zc + c["cx"] - win[0]) * sx, (c["fy"] * q[:, 1] / zc + c["cy"] - win[1]) * sy
    a, b, d = F[:, 0], F[:, 1], F[:, 2]; ok = (z[a] > .3) & (z[b] > .3) & (z[d] > .3); lo, hi = torch.minimum(torch.minimum(u[a], u[b]), u[d]), torch.maximum(torch.maximum(u[a], u[b]), u[d]); ok &= (hi > 0) & (lo < W); lo, hi = torch.minimum(torch.minimum(v[a], v[b]), v[d]), torch.maximum(torch.maximum(v[a], v[b]), v[d]); ok &= (hi > 0) & (lo < H)
    i = torch.nonzero(ok)[:, 0]; a, b, d = a[i], b[i], d[i]; ar = .5 * ((u[b] - u[a]) * (v[d] - v[a]) - (u[d] - u[a]) * (v[b] - v[a])).abs().clamp(max=4. * W * H); n = (ar * over).ceil().long() + 1; tot = int(n.sum())
    if tot > most: n = (n * (most / tot)).ceil().long()
    j = torch.repeat_interleave(torch.arange(len(i), device=dev), n); g = torch.Generator(device=dev).manual_seed(0); r1, r2 = torch.rand(len(j), device=dev, generator=g), torch.rand(len(j), device=dev, generator=g); f = r1 + r2 > 1; r1, r2 = torch.where(f, 1 - r1, r1)[:, None], torch.where(f, 1 - r2, r2)[:, None]
    p = q[a[j]] * (1 - r1 - r2) + q[b[j]] * r1 + q[d[j]] * r2; zz = p[:, 2].clamp(min=1e-3); x, y = ((c["fx"] * p[:, 0] / zz + c["cx"] - win[0]) * sx).floor().long(), ((c["fy"] * p[:, 1] / zz + c["cy"] - win[1]) * sy).floor().long(); k = (x >= 0) & (x < W) & (y >= 0) & (y < H); ix, zz, j, p = (y * W + x)[k], zz[k], j[k], p[k]
    D = torch.full((W * H,), float("inf"), device=dev).scatter_reduce(0, ix, zz, "amin"); fr = zz <= D[ix] + 1e-4; m = N[i[j[fr]]] @ R.T; vd = p[fr] / p[fr].norm(dim=1, keepdim=True); m = torch.where(((m * vd).sum(1) > 0)[:, None], -m, m); L = torch.tensor([-.35, -.62, -.70], device=dev); s = .18 + .82 * (m @ (L / L.norm())).clamp(min=0); I = torch.ones(W * H, device=dev); I[ix[fr]] = s
    I, D = I.view(H, W), D.view(H, W); hole = ~torch.isfinite(D); fill = -torch.nn.functional.max_pool2d(-torch.where(hole, torch.full_like(I, 9.), I)[None, None], 3, 1, 1)[0, 0]; I = torch.where(hole & (fill < 5), fill, I); return cv2.medianBlur((I.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), 3)


class Net:
    """a trained run, drawn without a mesh"""

    def __init__(self, f, dev, frac):
        import tools_shipsdf as T
        if dev == "cuda": torch.cuda.set_per_process_memory_fraction(frac)
        T.DEV = dev; d, _, m = f.partition(":"); ck = torch.load(Path(d) / (m or "model.pt"), map_location=dev, weights_only=False); ck["model"].setdefault("bend", torch.zeros(3, device=dev)); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=dev))
        n = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]); n.load_state_dict(ck["model"]); self.n = n.to(dev).eval(); self.n.asym_on = True; self.T, self.dev = T, dev; self.lo, self.hi = torch.tensor(ck["box_lo"], device=dev).float(), torch.tensor(ck["box_hi"], device=dev).float()

    def sdf(self, P): return torch.cat([self.n.sdf((a - self.T.CENTER.to(self.dev)) / self.T.SCALE) * self.T.SCALE for a in P.split(60000)])

    @torch.no_grad()
    def shade(self, c, win, W, H, box, before=8.0, behind=25.0):
        dev = self.dev; y, x = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij"); u, v = win[0] + (x.reshape(-1) + .5) * (win[2] - win[0]) / W, win[1] + (y.reshape(-1) + .5) * (win[3] - win[1]) / H
        R, t = torch.tensor(np.asarray(c["R"], np.float32), device=dev), torch.tensor(np.asarray(c["t"], np.float32), device=dev); C = -(R.T @ t); d = torch.stack([(u - c["cx"]) / c["fx"], (v - c["cy"]) / c["fy"], torch.ones(len(u), device=dev)], 1).float() @ R; d = d / d.norm(dim=1, keepdim=True); o = C.expand_as(d)
        near, far, hit = self.T.ray_box(o, d, self.lo, self.hi); q = np.array([[box[0][i], box[1][j], box[2][k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]); r = np.linalg.norm(q - C.cpu().numpy(), axis=1); s = torch.maximum(near + .02, torch.full_like(near, float(r.min()) - before)); far = torch.minimum(far, torch.full_like(far, float(r.max()) + behind))
        out = torch.full_like(s, float("nan")); run = hit & (s < far); ps, pv = s.clone(), torch.ones_like(s)
        for _ in range(260):
            a = torch.nonzero(run).squeeze(1)
            if not len(a): break
            w = self.sdf(o[a] + d[a] * s[a, None]); m = w < 0; f = (pv[a] / (pv[a] - w).clamp(min=1e-6)).clamp(0, 1); out[a[m]] = (ps[a] + (s[a] - ps[a]) * f)[m]; run[a[m]] = False; b = a[~m]; wb = w[~m]; ps[b], pv[b] = s[b], wb; s[b] = s[b] + (wb * .85).clamp(min=.012, max=1.5); run[b[s[b] > far[b]]] = False
        I = torch.ones(W * H, device=dev); a = torch.nonzero(torch.isfinite(out)).squeeze(1)
        for b in a.split(40000):
            P = o[b] + d[b] * out[b, None]; e = .012; g = torch.stack([self.sdf(P + e * k) - self.sdf(P - e * k) for k in torch.eye(3, device=dev)], 1); m = g / g.norm(dim=1, keepdim=True).clamp(min=1e-9); m = torch.where(((m * d[b]).sum(1) > 0)[:, None], -m, m) @ R.T; L = torch.tensor([-.35, -.62, -.70], device=dev); I[b] = .18 + .82 * (m @ (L / L.norm())).clamp(min=0)
        return (I.view(H, W).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("models", nargs="+"); ap.add_argument("--areas", default="lifeboat_bay,port_slot,stbd_slot,walk_port,walk_stbd"); ap.add_argument("--n", type=int, default=2); ap.add_argument("--w", type=int, default=460); ap.add_argument("--dev", default="cuda"); ap.add_argument("--names"); ap.add_argument("--points", default="work-rs-data2/ship-points/p5"); ap.add_argument("--pad", type=float, default=.06); ap.add_argument("--least", type=float, default=22, help="photo pixels per metre"); ap.add_argument("--gpu-frac", type=float, default=.2); o = ap.parse_args(); t0 = time.time()
    if o.dev == "cpu": torch.set_num_threads(3)
    z = np.load(Path(o.points) / "points.npz"); X, op, oc = z["X"].astype(np.float64), z["op"], z["oc"]; cams = SP.cameras(); boxes = {**SP.AREAS, **SP.RECESS}; views = []
    for a in o.areas.split(","):
        b = np.array(boxes[a], float).reshape(3, 2) if a in boxes else np.array([float(v) for v in a.split(":")]).reshape(3, 2); inb = ((X >= b[:, 0]) & (X <= b[:, 1])).all(1); cnt = np.bincount(oc[inb[op]], minlength=len(cams)); co = np.array([[b[0][i], b[1][j], b[2][k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]); mid = b.mean(1); cand = []
        for i in np.flatnonzero(cnt >= 12):
            c = cams[i]
            if o.names and not any(c["name"].startswith(s) for s in o.names.split(",")): continue
            q = co @ np.asarray(c["R"]).T + np.asarray(c["t"])
            if q[:, 2].min() < .5: continue
            u, v = c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]; full = np.array([u.min(), v.min(), u.max(), v.max()]); g = o.pad * (full[2:] - full[:2]); full += np.r_[-g, g]; win = np.array([max(full[0], 0), max(full[1], 0), min(full[2], c["w"]), min(full[3], c["h"])]); part = max(win[2] - win[0], 0) * max(win[3] - win[1], 0) / max((full[2] - full[0]) * (full[3] - full[1]), 1); pxm = c["fx"] / q[:, 2].mean(); d = -np.asarray(c["R"]).T @ np.asarray(c["t"]) - mid; d /= np.linalg.norm(d)
            if part > .55 and (pxm > o.least or o.names): cand.append((np.sqrt(cnt[i]) * min(pxm, 70) * part, i, win, d, pxm))
        got = []
        for s in sorted(cand, key=lambda s: -s[0]):
            if all(SP.scene_of(cams[s[1]]["name"]) != SP.scene_of(cams[g[1]]["name"]) and s[3] @ g[3] < np.cos(np.radians(16)) for g in got): got.append(s)
            if len(got) >= o.n: break
        views += [(a, i, win, pxm, b) for _, i, win, _, pxm in got]
        if not got: print(f"{a}: no photo with enough points in sight")
    M = []; old_c = {}
    for a in o.models:
        lab, f = a.split("=", 1); old = f.endswith("@run31")
        if Path(f.split(":")[0]).is_dir(): M.append((lab, False, Net(f, o.dev, o.gpu_frac), None, None)); print(f"{lab}: network ({time.time() - t0:.0f} s)", flush=True); continue
        V, F = (lambda z: (z["V"], z["F"]))(np.load(f.replace("@run31", ""))) if ".npz" in f else read_obj(f.replace("@run31", "")); V, F = torch.tensor(np.asarray(V, np.float32), device=o.dev), torch.tensor(np.asarray(F, np.int64), device=o.dev); N = torch.linalg.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = N / N.norm(dim=1, keepdim=True).clamp(min=1e-12); M.append((lab, old, V, F, N)); print(f"{lab}: {len(F)} faces ({time.time() - t0:.0f} s)", flush=True)
        if old and not old_c:
            import tools_object_masks as TM; from analysis.ship_frame_shift import fold
            old_c = {c["name"]: fold(c) for c in TM.cameras(Path("work-rs-data2/shipsdf/run31"), ba=Path("work-rs-data2/control-mesh-ba12"), trust="work-rs-data2/shipsdf/photo_trust_ba12_v4.txt")[0]}
    rows = []
    for a, i, win, pxm, bx in views:
        c = cams[i]; W = o.w; H = int(np.clip(round(W * (win[3] - win[1]) / (win[2] - win[0])), 60, 1.6 * W)); im = cv2.imdecode(np.fromfile(str(SP.BA / "dense/images" / c["name"]), np.uint8), 1); u0, v0, u1, v1 = np.round(win).astype(int); sc = min(1, 1.0 * W / (u1 - u0)); im = cv2.resize(im[v0:v1, u0:u1], (W, H), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC); T = [im]; tag = [f"{a}  {c['name'][:34]}  {pxm:.0f} px/m"]
        for lab, old, V, F, N in M:
            cc = old_c.get(c["name"]) if old else c
            T.append(np.full((H, W, 3), 230, np.uint8) if cc is None else cv2.cvtColor(V.shade(cc, win, W, H, bx) if isinstance(V, Net) else shade(V, F, N, cc, win, W, H, o.dev), cv2.COLOR_GRAY2BGR)); tag.append(lab)
        for q, s in zip(T, tag): cv2.putText(q, s, (6, 16), 0, .42, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(q, s, (6, 16), 0, .42, (0, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack([cv2.copyMakeBorder(q, 0, 4, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for q in T]))
    if rows: cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(o.out); print(f"wrote {o.out}: {len(rows)} rows ({time.time() - t0:.0f} s)")


if __name__ == "__main__": main()
