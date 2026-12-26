"""Rays aimed at the detailed areas, taken from the full-size photos (25 Dec 2026).

Training shrinks every photo to 1600 px and spreads its rays evenly over the ship, so the insides of the recesses, the stern and the decks get few rays, and those at
5-8 cm per pixel where the photos hold 2-3 cm. This tool collects, per area and per photo that really shows it (the first surface of the run's mesh along the ray lies in the
area), pixels of the full-size photo. tools_shipsdf.py --zone-pool <file> --zone-rays <n> then draws n extra rays per step from them: each area its share, and within an area the
views from either side, ahead, astern and above alike as far as they are sharp enough (as asked).
Only photo colours: no shape is given.

  python tools_shipsdf_zones.py --mesh work-rs-data2/shipsdf/run34/sdf_final.obj --out work-rs-data2/shipsdf/run35_inputs/zone_rays.npz [--every 1] [--per 2500] [--threads 4] [--areas more.json]

file: names, fx (full size), per group (area x photo) g_photo, g_zone, g_class, g_w, g_start, g_n, g_pxm; per pixel uv (n, 2: column, row in the full-size rectified photo), rgb."""
import argparse, json, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

import tools_ship_points as SP, tools_shipsdf as T
from tools_sil_eval import read_obj

BA = Path("work-rs-data2/control-mesh-ba13"); IN = Path("work-rs-data2/shipsdf/run32_inputs"); CLASS = ("port", "starboard", "ahead", "astern", "above")
WEIGHT = dict(lifeboat_bay=1.5, port_slot=1.2, port_panel=1.0, stbd_slot=1.2, stbd_boatbay=1.4, notch=.8, walk_port=1.3, walk_stbd=1.3, anchor_port=.6, anchor_stbd=.6, stern=1.5, aft_deck=1.0, stbd_bay=.7, port_crane=.5, mid_deck=.6, lifeboat=.7, aft_house=1.0, forecastle=1.0, compass=1.2)
log = lambda s: print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)


def zones(more=None):
    b = {k: SP.RECESS.get(k, SP.AREAS.get(k)) for k in WEIGHT}
    for k, a in (more or {}).items(): b[k] = a["box"]; WEIGHT[k] = a.get("w", 1.0)
    return list(b), np.array(list(b.values()), float).reshape(-1, 3, 2)


def samples(mesh, per_m2, seed=0):
    """points spread over the mesh: its vertices and random ones on bigger triangles"""
    p = Path(mesh); z = np.load(p) if p.suffix == ".npz" else None; V, F = (z["V"], z["F"]) if z is not None else read_obj(str(p))[:2]; V, F = np.asarray(V, np.float32), np.asarray(F, np.int64); a = .5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    r = np.random.default_rng(seed); j = np.repeat(np.arange(len(F)), r.poisson(a * per_m2)); q = r.random((len(j), 2), np.float32); s = q.sum(1) > 1; q[s] = 1 - q[s]; return np.concatenate([V, V[F[j, 0]] * (1 - q.sum(1))[:, None] + V[F[j, 1]] * q[:, :1] + V[F[j, 2]] * q[:, 1:]]).astype(np.float32)


def load(c, erode, cut):
    im = cv2.imdecode(np.fromfile(str(BA / "dense/images" / c["name"]), np.uint8), 1); m = cv2.imread(str(BA / "fusion-masks-orig" / (c["name"] + ".png")), 0)
    if im is None or m is None: return None, None
    e = erode.get(c["name"], 3.5); m = (m >= 128).astype(np.uint8)
    if e > 0: m = (cv2.distanceTransform(m, cv2.DIST_L2, 5) > e).astype(np.uint8)
    for p in cut.get(c["name"], []): cv2.fillPoly(m, [np.round(np.array(p, np.float64)).astype(np.int32)], 0)
    return im, m


def photo(c, S, bits, im, m, B, per, rng, cell_m=.12, tol=.2, least=8.0, most=60.0):
    """list of (zone, class, px per metre, uv, rgb)"""
    R, t = torch.tensor(np.asarray(c["R"]), dtype=torch.float32), torch.tensor(np.asarray(c["t"]), dtype=torch.float32); w, h = int(c["w"]), int(c["h"]); q = S @ R.T + t; z = q[:, 2]; k = z > .3; q, b = q[k], bits[k]; z = q[:, 2]; u, v = c["fx"] * q[:, 0] / z + c["cx"], c["fy"] * q[:, 1] / z + c["cy"]
    k = (u >= 0) & (v >= 0) & (u < w) & (v < h); u, v, z, b = u[k], v[k], z[k], b[k]
    if len(z) < 500 or not bool((b > 0).any()): return []
    zq = float(torch.quantile(z[b > 0][:200000], .1)); cell = int(np.clip(np.ceil(cell_m * c["fx"] / zq), 2, 64)); gw, gh = w // cell + 1, h // cell + 1; ix = (v // cell).long() * gw + (u // cell).long(); Z = torch.full((gw * gh,), 1e9).scatter_reduce_(0, ix, z, "amin"); s = (z < Z[ix] + tol) & (b > 0); ix, z, b = ix[s], z[s], b[s]; out, small = [], {}; C = -np.asarray(c["R"]).T @ np.asarray(c["t"])
    for j, box in enumerate(B):
        g = (b >> j) & 1 > 0
        if int(g.sum()) < 60: continue
        cells = torch.unique(ix[g]).numpy(); pxm = float(c["fx"] / z[g].median())
        if len(cells) < 25 or pxm < least: continue
        n = int(min(per * 2, len(cells) * cell * cell)); p = rng.choice(len(cells), n); uu = (cells[p] % gw) * cell + rng.integers(0, cell, n); vv = (cells[p] // gw) * cell + rng.integers(0, cell, n); ok = (uu < w) & (vv < h); uu, vv = uu[ok], vv[ok]; ok = m[vv, uu] > 0; uu, vv = uu[ok][:per], vv[ok][:per]
        if len(uu) < 60: continue
        f = 1.0 if pxm <= most else round(max(most / pxm, .05), 2)                                                      # nearer photos are averaged to ~2 cm: finer than that the model cannot show
        if f not in small: small[f] = im if f == 1 else cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        g_ = small[f]; col = g_[np.minimum((vv * f).astype(int), g_.shape[0] - 1), np.minimum((uu * f).astype(int), g_.shape[1] - 1)][:, ::-1]; d = C - box.mean(1); el = np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1]))); az = np.degrees(np.arctan2(d[1], d[0])); cl = 4 if el > 15 else 2 if abs(az) < 45 else 3 if abs(az) > 135 else 0 if az > 0 else 1
        out.append((j, cl, pxm, len(cells) * (cell / pxm) ** 2, np.c_[uu, vv].astype(np.int16), col.astype(np.uint8)))
    return out


def main(o):
    torch.set_num_threads(o.threads); t0 = time.time(); ov = json.load(open(IN / "cam_overrides_ba13.json", encoding="utf-8")); T.CAM_OVERRIDE = ov; cut = {k: v.get("tex_exclude") or [] for k, v in ov.items() if isinstance(v, dict)}; erode = {}
    for l in open(IN / "mask_growth_ba13.tsv", encoding="utf-8"):
        f = l.rstrip("\n").split("\t")
        if len(f) >= 2: erode[f[0]] = float(np.clip(-float(f[1]), 0, 6))
    trust = {c["name"] for c in SP.cameras()}; cams = sorted((c for c in T.read_cams(BA) if c["name"] in trust), key=lambda c: c["name"])[::o.every]; N, B = zones(json.load(open(o.areas, encoding="utf-8")) if o.areas else None); S = torch.from_numpy(samples(o.mesh, o.per_m2)); bits = torch.zeros(len(S), dtype=torch.int64)
    for j, b in enumerate(B): lo, hi = torch.tensor(b[:, 0] - .15, dtype=torch.float32), torch.tensor(b[:, 1] + .15, dtype=torch.float32); bits |= ((S >= lo) & (S <= hi)).all(1).long() << j
    log(f"{len(cams)} photos, {len(S)} surface points, {len(N)} areas"); G, UV, RGB, base = [], [], [], 0; rng = np.random.default_rng(0)
    with ThreadPoolExecutor(o.readers) as ex:
        ahead = {}
        for i, c in enumerate(cams):
            for k in range(i, min(i + o.readers + 2, len(cams))):
                if k not in ahead: ahead[k] = ex.submit(load, cams[k], erode, cut)
            im, m = ahead.pop(i).result()
            if im is None: continue
            for j, cl, pxm, area, uv, col in photo(c, S, bits, im, m, B, o.per, rng): G.append((i, j, cl, pxm, area, base, len(uv))); UV.append(uv); RGB.append(col); base += len(uv)
            if i % 100 == 99: log(f"{i + 1}/{len(cams)} photos, {base} pixels")
    G = np.array(G, float); g_i, g_z, g_c = (G[:, k].astype(int) for k in range(3)); pxm, area = G[:, 3], G[:, 4]; shot = np.array([re.sub(r"_\d+\.jpg$", "", cams[i]["name"]) for i in g_i]); w = np.zeros(len(G))
    for z in range(len(N)):                                                                                             # shares: area -> direction -> shot -> photo
        q = g_z == z; cls = [(c, np.flatnonzero(q & (g_c == c))) for c in range(5)]; cls = [(c, k) for c, k in cls if len(k)]; sh = np.array([min(1.0, np.percentile(pxm[k], 90) / 30) * min(1.0, area[k].max() / max(area[q].max(), 1e-9) * 2) * min(1.0, .4 + .2 * len(k)) for c, k in cls]); sh = sh / sh.sum() if len(cls) else sh
        for (c, k), s in zip(cls, sh):
            v = np.minimum(pxm[k], 60) ** 1.5 * np.sqrt(area[k]); _, a, cnt = np.unique(shot[k], return_inverse=True, return_counts=True); v = v / np.sqrt(cnt[a]); w[k] = WEIGHT[N[z]] * s * v / v.sum()
        log(f"{N[z]:13s} {q.sum():4d} photos: " + ", ".join(f"{CLASS[c]} {len(k)} ({100 * s:.0f}% of its rays, {np.average(pxm[k], weights=w[k]):.0f} px/m)" for (c, k), s in zip(cls, sh)))
    out = Path(o.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, names=np.array([c["name"] for c in cams]), fx=np.array([c["fx"] for c in cams]), zones=np.array(N), g_photo=g_i, g_zone=g_z, g_class=g_c, g_pxm=pxm.astype(np.float32), g_w=(w / w.sum()).astype(np.float32), g_start=G[:, 5].astype(np.int64), g_n=G[:, 6].astype(np.int64), uv=np.concatenate(UV), rgb=np.concatenate(RGB)); log(f"{len(G)} groups, {base} pixels -> {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--mesh", required=True); p.add_argument("--out", required=True); p.add_argument("--every", type=int, default=1); p.add_argument("--per", type=int, default=2500); p.add_argument("--per-m2", type=float, default=300); p.add_argument("--threads", type=int, default=4); p.add_argument("--readers", type=int, default=3); p.add_argument("--areas", help="json with more areas: {name: {box: [6], w}}"); main(p.parse_args())
