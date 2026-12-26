"""Straight side views of the ship's walls through the cameras of control-mesh-ba13, to read openings off in metres.

The wall is a plane (or a quadratic for the curved bow) through the flat patches of matched details (ties_ba13.npz); every
photo that sees it well is resampled onto it, so edges that lie in the wall fall on the same place in every photo.

usage (PYTHONPATH=.): python analysis/ship_side_views.py <region>[,region...] <out folder> [--ppm 60] [--top 9] [--photos a,b] [--sheet]
regions: see REG. Writes <out>/<region>.png (median of the photos, grid every metre, fine marks 0.25 m; yellow = the outline that
was used for run31 moved with the local shift, red = the outline in recess/openings_ba13.json when it is there), and with
--sheet the single photos side by side (<region>_photos.jpg)."""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from tools_sil_eval import read_cameras  # noqa: E402
from ship_frame_shift import Shift  # noqa: E402

I = Path("work-rs-data2/shipsdf/run32_inputs"); BA = Path("work-rs-data2/control-mesh-ba13")
# side (+1 port), x range, z range, surface kind, hole (left out of the fit: x0, x1, z0, z1)
REG = dict(port_bay=(1, (35.8, 46.6), (9.4, 16.6), "plane", (37.4, 45.2, 10.0, 15.6)), port_notch=(1, (28.4, 38.2), (12.6, 16.2), "plane", (29.3, 37.2, 13.3, 15.0)),
           port_paravane=(1, (25.4, 42.0), (6.7, 10.6), "plane", (27.0, 41.0, 7.2, 9.8)), stbd_paravane=(-1, (25.4, 42.0), (6.7, 10.6), "plane", (27.0, 41.0, 7.2, 9.8)),
           port_fwd=(1, (61.4, 72.6), (15.3, 19.3), "plane", (62.5, 71.2, 15.9, 18.5)), stbd_fwd=(-1, (61.4, 72.6), (15.3, 19.3), "plane", (62.5, 71.2, 15.9, 18.5)),
           port_anchor=(1, (84.8, 91.4), (5.9, 10.6), "quad", (86.0, 89.8, 6.7, 9.7)), stbd_anchor=(-1, (84.8, 91.4), (5.9, 10.6), "quad", (86.0, 89.8, 6.7, 9.7)))
OLD = dict(port_bay=["port_lifeboat_bay"], port_notch=["port_gangway_notch"], port_paravane=["port_paravane_tall", "port_paravane_low"], stbd_paravane=["stbd_paravane_tall", "stbd_paravane_low"],
           port_fwd=["port_fwd_cutaway"], stbd_fwd=["stbd_fwd_cutaway"], port_anchor=["port_anchor_pocket"], stbd_anchor=["stbd_anchor_pocket"])


def feats(kind, q): x, z = q[:, 0], q[:, 1]; return np.c_[np.ones(len(q)), x, z] if kind == "plane" else np.c_[np.ones(len(q)), x, z, x * x, x * z, z * z]


def wall(region, X, N):
    """outward distance t(x, z) = side * y of the wall, from the flat patches around the hole"""
    s, xr, zr, kind, h = REG[region]; t = s * X[:, 1]; k = (X[:, 0] > xr[0] - 1) & (X[:, 0] < xr[1] + 1) & (X[:, 2] > zr[0] - .7) & (X[:, 2] < zr[1] + .7) & (t > 2.0) & (np.abs(N[:, 1]) > (.8 if kind == "plane" else .5))
    k &= ~((X[:, 0] > h[0]) & (X[:, 0] < h[1]) & (X[:, 2] > h[2]) & (X[:, 2] < h[3])); q, t = X[k][:, [0, 2]], t[k]; c0 = np.array([np.mean(xr), np.mean(zr)]); A = feats(kind, q - c0)
    best = None; rng = np.random.default_rng(0)                                            # RANSAC, then least squares on what lies within 6 cm
    for _ in range(600):
        i = rng.choice(len(q), A.shape[1], replace=False)
        try: b = np.linalg.solve(A[i], t[i])
        except np.linalg.LinAlgError: continue
        g = np.abs(A @ b - t) < .06; sc = g.sum()
        if best is None or sc > best[0]: best = (sc, g)
    g = best[1]
    for _ in range(4): b = np.linalg.lstsq(A[g], t[g], rcond=None)[0]; g = np.abs(A @ b - t) < .07
    return (lambda Q: feats(kind, np.asarray(Q, float) - c0) @ b), dict(n=int(len(q)), on_wall=int(g.sum()), rms_cm=round(100 * float(np.sqrt(np.mean((A[g] @ b - t[g]) ** 2))), 1), lean_deg=round(float(np.degrees(np.arctan(b[2]))), 1), toe_deg=round(float(np.degrees(np.arctan(b[1]))), 1))


def trusted():
    out = {}
    for l in open(I / "photo_trust_ba13.txt", encoding="utf-8"):
        f = l.split()
        if len(f) >= 2 and not l.startswith("#"):
            try: out[f[0].casefold()] = float(f[1])
            except ValueError: pass
    return out


def scene(n): return "_".join(n.split("_")[:-1]) if "_s0" in n else n


def pick(region, w, cams, tr, top, names=None):
    """photos that see the whole region from outside, best resolution x squareness first, one per shot"""
    s, xr, zr, _, _ = REG[region]; c0 = np.array([np.mean(xr), 0, np.mean(zr)]); c0[1] = s * w([[c0[0], c0[2]]])[0]; G = np.array([[x, s * w([[x, z]])[0], z] for x in xr for z in zr]); out = []
    for c in cams:
        n = c["name"]
        if names and not any(n.casefold().startswith(q.casefold()) for q in names): continue
        if tr.get(n.casefold(), 9) > .6 and not names: continue
        C = -c["R"].T @ c["t"]; v = C - c0; d = np.linalg.norm(v); cs = s * v[1] / d; Y = G @ c["R"].T + c["t"]
        if cs < .55 or (Y[:, 2] < 1).any() or d < 20: continue
        uv = np.c_[c["fx"] * Y[:, 0] / Y[:, 2] + c["cx"], c["fy"] * Y[:, 1] / Y[:, 2] + c["cy"]]; inn = ((uv > 2) & (uv < [c["w"] - 3, c["h"] - 3])).all(1).mean()
        if inn < (.5 if not names else .01): continue
        out.append((c["fx"] / d * cs ** 1.5 * inn, n, c, c["fx"] / d, np.degrees(np.arccos(cs))))
    out.sort(key=lambda r: -r[0]); seen, sel = set(), []
    for r in out:
        if scene(r[1]) in seen and not names: continue
        seen.add(scene(r[1])); sel.append(r)
        if len(sel) == top: break
    return sel


def view(region, w, c, ppm, z_off=0.0):
    s, xr, zr, _, _ = REG[region]; W, H = int((xr[1] - xr[0]) * ppm), int((zr[1] - zr[0]) * ppm); xs = xr[0] + (np.arange(W) + .5) / ppm; zs = zr[1] - (np.arange(H) + .5) / ppm
    X, Z = np.meshgrid(xs, zs); T = w(np.c_[X.ravel(), Z.ravel()]).reshape(X.shape) + z_off; P = np.stack([X, s * T, Z], -1); Y = P @ c["R"].T + c["t"]
    u, v = c["fx"] * Y[..., 0] / Y[..., 2] + c["cx"], c["fy"] * Y[..., 1] / Y[..., 2] + c["cy"]; im = cv2.imread(str(BA / "dense/images" / c["name"]))
    if im is None: im = cv2.imread(str(BA / "realityscan/input" / c["name"]))
    k = c["fx"] / np.median(Y[..., 2]) / ppm                                                # photo pixels per picture pixel
    if k > 1.5: im = cv2.GaussianBlur(im, (0, 0), .45 * k)
    return cv2.remap(im, u.astype(np.float32), v.astype(np.float32), cv2.INTER_CUBIC, borderValue=(0, 0, 0)), (u > 1) & (v > 1) & (u < c["w"] - 2) & (v < c["h"] - 2)


def grid(img, region, ppm, flip):
    s, xr, zr, _, _ = REG[region]; H, W = img.shape[:2]; px = lambda x: int(round((x - xr[0]) * ppm)) if not flip else int(round((xr[1] - x) * ppm)); py = lambda z: int(round((zr[1] - z) * ppm))
    ov = img.copy()
    for x in np.arange(np.ceil(xr[0]), xr[1], 1): cv2.line(ov, (px(x), 0), (px(x), H), (255, 255, 0), 1); 
    for z in np.arange(np.ceil(zr[0]), zr[1], 1): cv2.line(ov, (0, py(z)), (W, py(z)), (255, 255, 0), 1)
    img = cv2.addWeighted(ov, .45, img, .55, 0)
    for x in np.arange(np.ceil(xr[0] * 4) / 4, xr[1], .25): cv2.line(img, (px(x), 0), (px(x), 6), (0, 255, 255), 1); cv2.line(img, (px(x), H - 7), (px(x), H), (0, 255, 255), 1)
    for z in np.arange(np.ceil(zr[0] * 4) / 4, zr[1], .25): cv2.line(img, (0, py(z)), (6, py(z)), (0, 255, 255), 1); cv2.line(img, (W - 7, py(z)), (W, py(z)), (0, 255, 255), 1)
    for x in np.arange(np.ceil(xr[0]), xr[1], 1): cv2.putText(img, f"{x:g}", (px(x) + 2, 18), 0, .45, (0, 0, 0), 3); cv2.putText(img, f"{x:g}", (px(x) + 2, 18), 0, .45, (0, 255, 255), 1)
    for z in np.arange(np.ceil(zr[0]), zr[1], 1): cv2.putText(img, f"{z:g}", (9, py(z) - 3), 0, .45, (0, 0, 0), 3); cv2.putText(img, f"{z:g}", (9, py(z) - 3), 0, .45, (0, 255, 255), 1)
    return img, px, py


def old_outlines():
    """run31's outlines (recess json written by build_recess.py)"""
    d = json.load(open("work-rs-data2/shipsdf/recess/recess_run31.json", encoding="utf-8"))["recesses"]; out = {}
    for r in d: out[r["name"]] = np.array(r["pts"], float) if r["shape"] == "poly" else np.array([(r["x"][1], r["z"][1]), (r["x"][0], r["z"][1]), (r["x"][0], r["z"][0]), (r["x"][1], r["z"][0])], float)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("regions"); ap.add_argument("out"); ap.add_argument("--ppm", type=float, default=60); ap.add_argument("--top", type=int, default=9); ap.add_argument("--photos"); ap.add_argument("--sheet", action="store_true"); ap.add_argument("--no-old", action="store_true"); o = ap.parse_args()
    cv2.setNumThreads(4); t0 = time.time(); out = Path(o.out); out.mkdir(parents=True, exist_ok=True); z = np.load(I / "ties_ba13.npz"); X, N = z["X"].astype(float), z["n"].astype(float); f = np.abs(N).sum(1) > 0; X, N = X[f], N[f]
    cams = read_cameras(BA); tr = trusted(); S = Shift(I / "shift_run31_ba13.npz"); old = old_outlines(); jp = Path("work-rs-data2/shipsdf/recess/openings_ba13.json"); new = json.load(open(jp, encoding="utf-8")) if jp.exists() else {}
    for region in (REG if o.regions == "all" else o.regions.split(",")):
        s, xr, zr, _, _ = REG[region]; w, wi = wall(region, X, N); sel = pick(region, w, cams, tr, o.top, o.photos.split(",") if o.photos else None); flip = s > 0; ims, val = [], []
        if not sel: print(region, "no photo"); continue
        for sc, n, c, pm, an in sel:
            im, ok = view(region, w, c, o.ppm); im = im.astype(np.float32); im[~ok] = np.nan; ims.append(im); val.append(ok)
        ref = np.nanmedian(ims[0], (0, 1)); ims = [im * np.clip(ref.mean() / np.maximum(np.nanmedian(im, (0, 1)).mean(), 1), .5, 2) for im in ims]; med = np.nan_to_num(np.nanmedian(np.stack(ims), 0)).clip(0, 255).astype(np.uint8)
        def finish(im):
            im = np.nan_to_num(im).clip(0, 255).astype(np.uint8); im = im[:, ::-1].copy() if flip else im; g, px, py = grid(im, region, o.ppm, flip)
            for nm in OLD[region]:
                if nm in old and not o.no_old:
                    P = old[nm]; m, inf = S.fit(np.c_[P[:, 0], s * w(P), P[:, 1]], 1.2, sel=lambda Q: s * Q[:, 1] > 3); Q = P + m[:, [0, 2]]; cv2.polylines(g, [np.array([(px(a), py(b)) for a, b in Q])], True, (0, 230, 255), 1, cv2.LINE_AA)
                if nm in new: cv2.polylines(g, [np.array([(px(a), py(b)) for a, b in new[nm]["pts"]])], True, (0, 0, 255), 1, cv2.LINE_AA)
            return g
        cv2.imwrite(str(out / f"{region}.png"), finish(med)); print(f"{region}: wall {wi}; " + ", ".join(f"{n[:28]} {pm:.0f} px/m {an:.0f} deg" for _, n, _, pm, an in sel) + f" ({time.time() - t0:.0f} s)", flush=True)
        if o.sheet:
            tl = []
            for (sc, n, c, pm, an), im in zip(sel, ims): g = finish(im); cv2.putText(g, f"{n[:34]} {pm:.0f} px/m {an:.0f} deg", (40, g.shape[0] - 14), 0, .5, (0, 0, 0), 3); cv2.putText(g, f"{n[:34]} {pm:.0f} px/m {an:.0f} deg", (40, g.shape[0] - 14), 0, .5, (0, 255, 0), 1); tl.append(g)
            cols = 2 if tl[0].shape[1] > 700 else 3; tl += [np.zeros_like(tl[0])] * (-len(tl) % cols); cv2.imwrite(str(out / f"{region}_photos.jpg"), np.vstack([np.hstack(tl[i:i + cols]) for i in range(0, len(tl), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__": main()
