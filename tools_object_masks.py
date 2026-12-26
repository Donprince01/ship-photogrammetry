"""Masks of one object (a crane, a davit, the lifeboat, the work boat) in every photo that shows it, for an object-only
ShipSDF run (2026-12-21).

The object is described in work-rs-data2/objects/<name>/object.json (BA12 frame, metres, y > 0 = port, z up):
  box      [x0, x1, y0, y1, z0, z1]  the volume the object run reconstructs
  own      [{"box": [...]}, {"cyl": [xc, yc, r, z0, z1], "ymax": y}, ...]  where the run's mesh has the object's blob.
  own_parts  ["dreggen_crane", ...]  (optional) parts of the run's mesh (its _parts.json) that stand in for the object.
           Those faces are not occluders; all other faces of the mesh are (deck, bulwark, superstructure in front of or
           behind the object).
  pos      [[x, y, z], ...]  points inside the object: SAM positive prompts where they are in view
  neg      [[x, y, z], ...]  points on nearby surfaces that are not the object: SAM negative prompts where in view
  exclude  [names]  photos with the object in another pose or absent: a name ending in .jpg matches exactly, others
           are prefixes
Photos: the run's usable photos (not dropped by the run, distrust <= 0.6, not left out as misplaced by any texture run of
the run, no DO NOT USE / _doubles / unplaced names), cameras as the run uses them (on-deck overrides, learned rotation).

usage (from the project root, PYTHONPATH=.):
  python tools_object_masks.py scan <name> [--run work-rs-data2/shipsdf/run31] [--mesh sdf_recess7_obj] [--min-px 40]
      which photos see the object and how much of it is not hidden behind the rest of the ship: <obj>/scan.csv,
      contact sheets <obj>/sheets/scan_<k>.jpg (one tile per video scene: its best frame; red box = object box,
      green dots = blob in view, grey = blob hidden)
  python tools_object_masks.py sam <name> [--min-vis 0.3] [--only a.jpg,b.jpg] [--sheet-only]
      SAM 2.1 mask of the object in each scanned photo with enough of it in view (not excluded): prompt = box around the
      projected blob (the part not hidden behind the rest of the ship) + the object's pos points in view (positive) +
      its neg points in view and not behind the blob (negative), on a crop around the object (so a small object still
      fills SAM's 1024 px input). Writes <obj>/masks/<photo>.png (full-res, 255 = object), <obj>/masks/prompts.json and
      review sheets <obj>/sheets/sam_<k>.jpg (mask in red, box, + positive, x negative)
"""
import argparse
import csv
import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn

import tools_shipsdf as T
from tools_sil_eval import read_obj

DEV = "cuda"
BA = Path(os.environ.get("TURVA_BA", "work-rs-data2/control-mesh-ba12"))          # TURVA_BA / TURVA_TRUST: another camera set (control-mesh-ba13)
TRUST = os.environ.get("TURVA_TRUST", "work-rs-data2/shipsdf/photo_trust_ba12_v4.txt")
OBJ = Path("work-rs-data2/objects")
BAD = ("DO NOT USE", "_doubles", "unplaced")
SCENE = re.compile(r"^(.+_s\d{3})_\d{4}\.jpg$", re.I)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def scene_of(name):
    m = SCENE.match(name)
    return m.group(1) if m else name


def load_object(name):
    d = OBJ / name
    return d, json.load(open(d / "object.json", encoding="utf-8"))


def in_shapes(P, shapes):
    """P (n, 3) numpy: inside any of the shapes ({"box": [...]} or {"cyl": [xc, yc, r, z0, z1], "ymax": y})"""
    m = np.zeros(len(P), bool)
    for s in shapes:
        if "box" in s:
            b = s["box"]
            m |= ((P[:, 0] >= b[0]) & (P[:, 0] <= b[1]) & (P[:, 1] >= b[2]) & (P[:, 1] <= b[3]) & (P[:, 2] >= b[4]) & (P[:, 2] <= b[5]))
        if "cyl" in s:
            xc, yc, r, z0, z1 = s["cyl"][:5]
            c = ((P[:, 0] - xc) ** 2 + (P[:, 1] - yc) ** 2 <= r * r) & (P[:, 2] >= z0) & (P[:, 2] <= z1)
            if "ymax" in s:
                c &= P[:, 1] <= s["ymax"]
            if "ymin" in s:
                c &= P[:, 1] >= s["ymin"]
            m |= c
        if "prism" in s:                                  # convex outline in the side view (x, z) between two y values
            h = cv2.convexHull(np.array(s["prism"], np.float32))[:, 0].astype(np.float64); a, b = h, np.roll(h, -1, 0); e = b - a
            n = np.stack([e[:, 1], -e[:, 0]], 1); n *= np.sign(((a - h.mean(0)) * n).sum(1))[:, None]; g = s.get("grow", 0.0)
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            for k in range(0, len(P), 1_000_000):
                Q = P[k:k + 1_000_000]; m[k:k + 1_000_000] |= (((Q[:, None, [0, 2]] - a[None]) * n[None]).sum(2).max(1) <= g) & (Q[:, 1] >= s["y"][0] - g) & (Q[:, 1] <= s["y"][1] + g)
    return m


def load_mesh(run, mesh):
    """V (float32), F (int32) of <run>/<mesh>.obj, cached next to the objects (reading the OBJ takes a minute)"""
    cache = OBJ / f"_mesh_{run.name}_{mesh}.npz"
    src = run / f"{mesh}.obj"
    if cache.is_file() and cache.stat().st_mtime > src.stat().st_mtime:
        z = np.load(cache)
        return z["V"], z["F"]
    V, F = read_obj(src)
    V, F = V.astype(np.float32), F.astype(np.int32)
    np.savez(cache, V=V, F=F)
    return V, F


def cameras(run, ba=BA, trust=TRUST, align=None):
    """the run's usable photos with its camera model; returns cams (list of dicts with C, w) and the distrust table.
    align = an object's align.json (tools_object_align.py): only its photos, with their cameras corrected at that object"""
    ck = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    T.CAM_OVERRIDE = ck.get("cam_override") or None
    drop = {n for n, d in zip(ck["names"], ck.get("drop", [False] * len(ck["names"]))) if d}
    distrust = {}
    if trust and Path(trust).is_file():
        for l in open(trust, encoding="utf-8"):
            f_ = l.rstrip("\n").split("\t")
            if len(f_) >= 2:
                try:
                    distrust[f_[0]] = float(f_[1])
                except ValueError:
                    pass
    mis = set()
    for j in (run / "tex").glob("*.json"):
        try:
            for e in json.load(open(j, encoding="utf-8")).get("misplaced_photos_left_out", []):
                mis.add(e["photo"])
        except (ValueError, KeyError):
            pass
    corr = {}
    if (run / "camera_corrections.csv").is_file():
        for l in list(open(run / "camera_corrections.csv", encoding="utf-8"))[1:]:
            f_ = l.strip().split(",")
            corr[f_[0]] = np.array([float(v) for v in f_[1:4]]) * 1e-3
    names = set(ck["names"])
    cams = []
    for c in T.read_cams(ba):
        n = c["name"]
        if n not in names or n in drop or distrust.get(n, 0.0) > 0.6 or n in mis or any(b in n for b in BAD):
            continue
        c["C"] = -c["R"].T @ c["t"]
        c["rot"] = corr.get(n, np.zeros(3))          # c["w"], c["h"] stay the image size
        cams.append(c)
    log(f"{len(cams)} usable photos of {run.name} ({len(drop)} dropped by the run, {len(mis)} misplaced in its texture runs, "
        f"distrust > 0.6 left out)")
    if align:
        A = json.load(open(align, encoding="utf-8"))["cams"]
        cams = [c for c in cams if c["name"] in A]
        for c in cams:
            a = A[c["name"]]
            c["R"], c["C"], c["rot"] = np.array(a["R"], np.float64), np.array(a["C"], np.float64), np.zeros(3)
            c["t"], c["fx"], c["fy"], c["shift"] = -c["R"] @ c["C"], c["fx"] * a["zoom"], c["fy"] * a["zoom"], a.get("shift_m", 0.0)
        log(f"{len(cams)} of them have a camera corrected at the object ({align})")
    return cams, distrust


def project(X, c):
    """BA points (n, 3) torch -> u, v (full-res px), z (camera-axis cosine of the direction), dist (m); the run's camera
    model: the learned small per-photo rotation is undone as in tools_shipsdf_texture.py"""
    C = torch.as_tensor(c["C"], dtype=torch.float32, device=X.device)
    R = torch.as_tensor(c["R"], dtype=torch.float32, device=X.device)
    w = torch.as_tensor(c["rot"], dtype=torch.float32, device=X.device)
    d = X - C
    dist = d.norm(dim=1).clamp(min=1e-6)
    dn = d / dist[:, None]
    dc = dn - torch.cross(w.expand_as(dn), dn, dim=1)
    q = dc @ R.T
    zc = q[:, 2].clamp(min=1e-6)
    return c["fx"] * q[:, 0] / zc + c["cx"], c["fy"] * q[:, 1] / zc + c["cy"], q[:, 2], dist


def depth_map(splat, c, crop, sc):
    """z-buffer (distance, m) of splat points in the crop (u0, v0, u1, v1 full-res px) at scale sc; 1e9 = empty"""
    u0, v0, u1, v1 = crop
    Ws, Hs = max(4, int(np.ceil((u1 - u0) * sc))), max(4, int(np.ceil((v1 - v0) * sc)))
    zb = torch.full((Hs * Ws,), 1e9, device=DEV)
    if len(splat):
        u, v, z, dist = project(splat, c)
        ok = (z > 0.05) & (u >= u0) & (u < u1) & (v >= v0) & (v < v1)
        ii = ((v[ok] - v0) * sc).long().clamp(0, Hs - 1) * Ws + ((u[ok] - u0) * sc).long().clamp(0, Ws - 1)
        zb.scatter_reduce_(0, ii, dist[ok], reduce="amin")
        zb = -Fn.max_pool2d(-zb.view(1, 1, Hs, Ws), 3, 1, 1).view(-1)          # close 1-px gaps
    return zb.view(Hs, Ws)


def excluded(name, ob):
    for e in ob.get("exclude", []):
        if (name == e) if e.lower().endswith(".jpg") else name.startswith(e):
            return True
    return False


def box_corners(b):
    return np.array([[x, y, z] for x in b[:2] for y in b[2:4] for z in b[4:6]], np.float64)


def own_faces(V, F, ob, run, mesh):
    """faces of the object's stand-in in the run's mesh: face centres inside ob["own"] shapes (the network's blob), plus
    every face of the mesh parts named in ob["own_parts"] (stowed_objects.py parts, in <run>/<mesh>_parts.json order)"""
    own = in_shapes(V[F].mean(1), ob.get("own", []))
    names = ob.get("own_parts") or []
    if names:
        j = json.load(open(Path(run) / f"{mesh}_parts.json", encoding="utf-8"))
        k = len(F) - sum(p_["faces"] for p_ in j["parts"])
        found = set()
        for p_ in j["parts"]:
            if p_["name"] in names:
                own[k:k + p_["faces"]] = True
                found.add(p_["name"])
            k += p_["faces"]
        if set(names) - found:
            raise SystemExit(f"own_parts not in {mesh}_parts.json: {sorted(set(names) - found)}")
    return own


def scan(o):
    run = Path(o.run)
    d, ob = load_object(o.name)
    (d / "sheets").mkdir(exist_ok=True)
    cams, distrust = cameras(run)
    V, F = load_mesh(run, o.mesh)
    own = own_faces(V, F, ob, run, o.mesh)
    b = np.array(ob["box"], np.float64)
    log(f"mesh {o.mesh}: {len(F)} faces, {int(own.sum())} in the object's own volume (its blob)")
    Vt = torch.as_tensor(V, device=DEV)
    Ft = torch.as_tensor(F.astype(np.int64), device=DEV)
    ownt = torch.as_tensor(own, device=DEV)
    term = torch.cat([Vt[Ft[~ownt]].mean(1), Vt[torch.unique(Ft[~ownt])]])      # occluders: everything but the blob
    blob = Vt[Ft[ownt]].mean(1)
    corners = torch.as_tensor(box_corners(b), dtype=torch.float32, device=DEV)
    rows = []
    for c in cams:
        n = c["name"]
        u, v, z, dist = project(corners, c)
        if (z <= 0.05).any():
            continue                                    # camera at or inside the box: not handled here
        W, H = c["w"], c["h"]
        lu, hu, lv, hv = float(u.min()), float(u.max()), float(v.min()), float(v.max())
        u0, v0, u1, v1 = max(0.0, lu), max(0.0, lv), min(float(W), hu), min(float(H), hv)
        if u1 <= u0 or v1 <= v0:
            continue
        a_in, a_all = (u1 - u0) * (v1 - v0), (hu - lu) * (hv - lv)
        if np.sqrt(a_in) < o.min_px or a_in < 0.3 * a_all:
            continue
        pxm = c["fx"] / float(dist.mean())                       # px per metre at the object
        sc = min(1.0, (1 / 0.05) / pxm)                          # depth pixels of ~5 cm at the object
        zt = depth_map(term, c, (u0, v0, u1, v1), sc)
        Hs, Ws = zt.shape
        ub, vb, zb, db = project(blob, c)
        ok = (zb > 0.05) & (ub >= u0) & (ub < u1) & (vb >= v0) & (vb < v1)
        nin = int(ok.sum())
        if nin == 0:
            continue
        iy = ((vb[ok] - v0) * sc).long().clamp(0, Hs - 1); ix = ((ub[ok] - u0) * sc).long().clamp(0, Ws - 1)
        vis = db[ok] <= zt[iy, ix] + 0.25
        cov = torch.zeros(Hs * Ws, device=DEV)
        cov[(iy * Ws + ix)[vis]] = 1
        cov = Fn.max_pool2d(cov.view(1, 1, Hs, Ws), 3, 1, 1)
        vis_px = float(cov.sum()) / sc ** 2
        rows.append(dict(photo=n, scene=scene_of(n), w=W, h=H, box_px=round(float(np.sqrt(a_in))), px_per_m=round(pxm, 1),
                         blob_in_frame=nin, vis_frac=round(float(vis.float().mean()), 3), vis_px=round(vis_px),
                         distrust=distrust.get(n, 0.0), excluded=int(excluded(n, ob)),
                         crop=[round(u0), round(v0), round(u1), round(v1)], dist=round(float(dist.mean()), 1)))
    rows.sort(key=lambda r: -r["vis_px"])
    with open(d / "scan.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    scenes = {}
    for r in rows:
        scenes.setdefault(r["scene"], []).append(r)
    log(f"{len(rows)} photos see the box ({len(scenes)} scenes); {sum(r['vis_frac'] >= 0.3 for r in rows)} with >= 30 % of the "
        f"blob in view; {sum(r['excluded'] for r in rows)} excluded by name")
    # contact sheets: best frame of each scene
    tiles = []
    best = sorted((max(v, key=lambda r: r["vis_px"]) for v in scenes.values()), key=lambda r: -r["vis_px"])
    for r in best:
        im = cv2.imdecode(np.fromfile(str(BA / "dense/images" / r["photo"]), np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        u0, v0, u1, v1 = r["crop"]
        pu, pv = int(0.12 * (u1 - u0)) + 4, int(0.12 * (v1 - v0)) + 4
        u0, v0, u1, v1 = max(0, u0 - pu), max(0, v0 - pv), min(im.shape[1], u1 + pu), min(im.shape[0], v1 + pv)
        cr = im[v0:v1, u0:u1]
        s = 300 / max(cr.shape[:2])
        cr = cv2.resize(cr, (max(1, round(cr.shape[1] * s)), max(1, round(cr.shape[0] * s))), interpolation=cv2.INTER_AREA)
        t = np.full((330, 300, 3), 32, np.uint8)
        t[30:30 + cr.shape[0], :cr.shape[1]] = cr
        col = (0, 0, 255) if r["excluded"] else (0, 255, 0)
        cv2.putText(t, r["photo"][:44], (2, 11), 0, 0.36, col, 1)
        cv2.putText(t, f"{len(scenes[r['scene']])} fr  vis {r['vis_frac']:.2f}  {r['px_per_m']:.0f} px/m", (2, 25), 0, 0.36, col, 1)
        tiles.append(t)
    per = 30
    for k in range(0, len(tiles), per):
        part = tiles[k:k + per]
        part += [np.zeros_like(tiles[0])] * ((-len(part)) % 6)
        sheet = np.vstack([np.hstack(part[i:i + 6]) for i in range(0, len(part), 6)])
        f_ = d / "sheets" / f"scan_{k // per}.jpg"
        cv2.imwrite(str(f_), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        log(f"wrote {f_}")
    return rows

def visible(P, c, zt, crop, sc, tol=0.3):
    """BA points P (n, 3) torch: in the crop, in front of the camera and not behind the depth map zt (+tol m)"""
    u, v, z, dist = project(P, c)
    u0, v0, u1, v1 = crop
    Hs, Ws = zt.shape
    inb = (z > 0.05) & (u >= u0) & (u < u1) & (v >= v0) & (v < v1)
    iy = ((v - v0) * sc).long().clamp(0, Hs - 1); ix = ((u - u0) * sc).long().clamp(0, Ws - 1)
    return inb & (dist <= zt[iy, ix] + tol), u, v, dist


def sam_masks(o):
    run = Path(o.run)
    d, ob = load_object(o.name)
    (d / "masks").mkdir(exist_ok=True); (d / "sheets").mkdir(exist_ok=True)
    cams = {c["name"]: c for c in cameras(run)[0]}
    rows = list(csv.DictReader(open(d / "scan.csv", encoding="utf-8")))
    only = set(o.only.split(",")) if o.only else None
    sel = [r for r in rows if r["photo"] in cams and not excluded(r["photo"], ob) and float(r["vis_frac"]) >= o.min_vis
           and (only is None or r["photo"] in only)]
    log(f"{len(sel)} photos to mask (of {len(rows)} scanned; vis >= {o.min_vis}, not excluded)")
    V, F = load_mesh(run, o.mesh)
    own = own_faces(V, F, ob, run, o.mesh)
    Vt = torch.as_tensor(V, device=DEV)
    Ft = torch.as_tensor(F.astype(np.int64), device=DEV)
    ownt = torch.as_tensor(own, device=DEV)
    term = torch.cat([Vt[Ft[~ownt]].mean(1), Vt[torch.unique(Ft[~ownt])]])
    blob = torch.cat([Vt[Ft[ownt]].mean(1), Vt[torch.unique(Ft[ownt])]])
    pos = torch.tensor(ob.get("pos", []), dtype=torch.float32, device=DEV).reshape(-1, 3)
    neg = torch.tensor(ob.get("neg", []), dtype=torch.float32, device=DEV).reshape(-1, 3)
    pj = d / "masks" / "prompts.json"
    prompts = json.load(open(pj, encoding="utf-8")) if pj.is_file() else {}
    sam = None
    if not o.sheet_only:
        import config
        from ultralytics import SAM
        sam = SAM(config.SAM_MODEL)
    tiles = []
    for k, r in enumerate(sel):
        n = r["photo"]; c = cams[n]
        W, H = c["w"], c["h"]
        crop = [float(v) for v in json.loads(r["crop"])]
        pxm = float(r["px_per_m"])
        sc = min(1.0, (1 / 0.04) / pxm)
        zt = depth_map(term, c, crop, sc)
        zb = depth_map(blob, c, crop, sc)
        vb, ub, vvb, _ = visible(blob, c, zt, crop, sc)
        if int(vb.sum()) < 20:
            continue
        bu, bv = ub[vb], vvb[vb]
        box = [float(bu.min()), float(bv.min()), float(bu.max()), float(bv.max())]
        pw, ph = 0.06 * (box[2] - box[0]) + 3, 0.06 * (box[3] - box[1]) + 3
        box = [max(0.0, box[0] - pw), max(0.0, box[1] - ph), min(float(W), box[2] + pw), min(float(H), box[3] + ph)]
        pts, labs = [], []
        if len(pos):
            vp, up, vvp, _ = visible(pos, c, zt, crop, sc)
            for i in torch.nonzero(vp).flatten().tolist():
                pts.append([float(up[i]), float(vvp[i])]); labs.append(1)
        if len(neg):
            vn, un, vvn, dn = visible(neg, c, zt, crop, sc, tol=0.25)
            Hs, Ws = zb.shape
            iy = ((vvn - crop[1]) * sc).long().clamp(0, Hs - 1); ix = ((un - crop[0]) * sc).long().clamp(0, Ws - 1)
            front = zb[iy, ix] < dn - 0.3                                     # the blob is in front of it: may be object
            for i in torch.nonzero(vn & ~front).flatten().tolist():
                if box[0] <= float(un[i]) <= box[2] and box[1] <= float(vvn[i]) <= box[3]:
                    pts.append([float(un[i]), float(vvn[i])]); labs.append(0)
        # SAM crop: the box with context around it, at least 256 px
        cw, ch = box[2] - box[0], box[3] - box[1]
        side = max(256.0, 1.6 * max(cw, ch))
        cx_, cy_ = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        x0, y0 = int(max(0, cx_ - side / 2)), int(max(0, cy_ - side / 2))
        x1, y1 = int(min(W, cx_ + side / 2)), int(min(H, cy_ + side / 2))
        im = cv2.imdecode(np.fromfile(str(BA / "dense/images" / n), np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        cim = im[y0:y1, x0:x1]
        full = np.zeros((H, W), np.uint8)
        if sam is not None:
            bx = [box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0]
            kw = dict(bboxes=[bx], verbose=False)
            if pts:
                kw.update(points=[[[p[0] - x0, p[1] - y0] for p in pts]], labels=[labs])
            res = sam(np.ascontiguousarray(cim), **kw)[0]
            if res.masks is not None and len(res.masks.data):
                m = (res.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8) * 255
                if m.shape != cim.shape[:2]:
                    m = cv2.resize(m, (cim.shape[1], cim.shape[0]), interpolation=cv2.INTER_NEAREST)
                full[y0:y1, x0:x1] = m
            cv2.imwrite(str(d / "masks" / (n + ".png")), full)
            prompts[n] = dict(box=[round(v, 1) for v in box], points=[[round(a, 1) for a in p] for p in pts], labels=labs,
                              crop=[x0, y0, x1, y1], area=int((full > 0).sum()))
        else:
            mf = d / "masks" / (n + ".png")
            if mf.is_file():
                full = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
        # review tile
        t = cim.copy()
        mm = full[y0:y1, x0:x1] > 0
        t[mm] = (0.45 * t[mm] + 0.55 * np.array([40, 40, 255])).astype(np.uint8)
        cnt, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(t, cnt, -1, (0, 0, 255), max(1, int(round(max(t.shape[:2]) / 400))))
        lw = max(1, int(round(max(t.shape[:2]) / 300)))
        cv2.rectangle(t, (int(box[0] - x0), int(box[1] - y0)), (int(box[2] - x0), int(box[3] - y0)), (255, 200, 0), lw)
        for p, l in zip(pts, labs):
            q = (int(p[0] - x0), int(p[1] - y0))
            if l:
                cv2.drawMarker(t, q, (0, 255, 0), cv2.MARKER_CROSS, 6 * lw + 6, lw + 1)
            else:
                cv2.drawMarker(t, q, (255, 0, 255), cv2.MARKER_TILTED_CROSS, 6 * lw + 6, lw + 1)
        s_ = 360 / max(t.shape[:2])
        t = cv2.resize(t, (max(1, round(t.shape[1] * s_)), max(1, round(t.shape[0] * s_))), interpolation=cv2.INTER_AREA)
        tile = np.full((384, 360, 3), 32, np.uint8)
        tile[24:24 + t.shape[0], :t.shape[1]] = t
        cv2.putText(tile, n[:50], (2, 10), 0, 0.36, (0, 255, 0), 1)
        cv2.putText(tile, f"vis {float(r['vis_frac']):.2f}  {pxm:.0f} px/m  {sum(labs)}+ {len(labs) - sum(labs)}-", (2, 21), 0, 0.36,
                    (0, 255, 0), 1)
        tiles.append(tile)
        if (k + 1) % 20 == 0:
            log(f"{k + 1}/{len(sel)}")
    if sam is not None:
        json.dump(prompts, open(pj, "w", encoding="utf-8"), indent=0)
    per = 20
    for k in range(0, len(tiles), per):
        part = tiles[k:k + per]
        part += [np.zeros_like(tiles[0])] * ((-len(part)) % 5)
        sheet = np.vstack([np.hstack(part[i:i + 5]) for i in range(0, len(part), 5)])
        f_ = d / "sheets" / f"sam{'_' + o.tag if o.tag else ''}_{k // per}.jpg"
        cv2.imwrite(str(f_), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        log(f"wrote {f_}")


# ----------------------------------------------------------------------------------------------- shapes, masks per part
def shape_box(s):
    """a shape as a box in its own frame: centre, axes (rows), half sizes. {"box": [x0,x1,y0,y1,z0,z1]} or
    {"seg": [p, q], "hy", "hh"}: a bar from p to q (same y), hy half its width across the ship, hh half its height"""
    if "box" in s:
        b = np.array(s["box"], np.float64)
        return (b[0::2] + b[1::2]) / 2, np.eye(3), (b[1::2] - b[0::2]) / 2
    p, q = np.array(s["seg"][:3], np.float64), np.array(s["seg"][3:], np.float64)
    L = np.linalg.norm(q - p); a = (q - p) / L; y = np.array([0.0, 1.0, 0.0]); y = y - a * (a @ y); y /= np.linalg.norm(y)
    return (p + q) / 2, np.stack([a, y, np.cross(a, y)]), np.array([L / 2, s["hy"], s["hh"]])


def shape_corners(s, grow=0.0):
    """corner points; also for {"prism": [[x, z], ...], "y": [y0, y1]} (convex outline in the side view)"""
    if "prism" in s:
        P = np.array(s["prism"], np.float64); m = P.mean(0); d = P - m
        P = m + d * (1 + grow / np.maximum(np.linalg.norm(d, axis=1), 1e-6))[:, None]
        return np.array([[x, y, z] for x, z in P for y in (s["y"][0] - grow, s["y"][1] + grow)])
    c, A, h = shape_box(s)
    g = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], np.float64) * (h + grow)
    return c + g @ A


def silhouette(s, c, crop, scale, grow=0.0):
    """filled outline of a shape in the crop (x0, y0, x1, y1) at the scale; None when it is partly behind the camera"""
    P = torch.as_tensor(shape_corners(s, grow), dtype=torch.float32)
    u, v, z, _ = project(P, c)
    x0, y0, x1, y1 = crop
    m = np.zeros((max(1, round((y1 - y0) * scale)), max(1, round((x1 - x0) * scale))), np.uint8)
    if (z <= 0.05).any():
        return None
    h = cv2.convexHull(np.stack([(u.numpy() - x0) * scale, (v.numpy() - y0) * scale], 1).astype(np.float32))
    cv2.fillPoly(m, [np.round(h[:, 0]).astype(np.int32)], 255)
    return m


def applies(s, name, C, ymid):
    """does a shape count for this photo: "only" / "not" (name prefixes), "from" (the side of the object the camera is on)"""
    if s.get("only") and not any(name.startswith(a) for a in s["only"]) or any(name.startswith(a) for a in s.get("not", [])):
        return False
    return not s.get("from") or (s["from"] == "port") == (C[1] > ymid)


def hidden_by(P, C, shapes):
    """points P behind one of the shapes, seen from C"""
    out = np.zeros(len(P), bool)
    d = P - C; L = np.linalg.norm(d, axis=1); d = d / L[:, None]
    for s in shapes:
        c, A, h = shape_box(s)
        o_, dd = (C - c) @ A.T, d @ A.T; dd = np.where(np.abs(dd) < 1e-9, 1e-9, dd)
        ta, tb = (-h - o_) / dd, (h - o_) / dd
        t0, t1 = np.minimum(ta, tb).max(1), np.maximum(ta, tb).min(1)
        out |= (t1 > np.maximum(t0, 0)) & (t0 < L - 0.05)
    return out


def tidy(m, area):
    """mask (bool) without specks and pinholes smaller than area (px)"""
    for v in (True, False):
        n, lab, st, _ = cv2.connectedComponentsWithStats((m == v).astype(np.uint8), connectivity=4 if v else 8)
        small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < area); small = small[small > 0]
        if len(small):
            m = np.where(np.isin(lab, small), not v, m)
    return m


def part_masks(o):
    """object.json "parts": every part of the object prompted on its own (its outline as the box, its visible points, the
    object's negative points), cut to the part's outline + --grow; the mask is their union. Mask values: 255 object, 0 not
    the object, 110 unknown (a part that is hidden, or where SAM ran over its outline)"""
    run = Path(o.run)
    d, ob = load_object(o.name)
    md = d / o.masks
    md.mkdir(exist_ok=True); (d / "sheets").mkdir(exist_ok=True)
    cams = cameras(run, align=o.align)[0]
    only = set(o.only.split(",")) if o.only else None
    sel = [c for c in cams if not excluded(c["name"], ob) and (only is None or c["name"] in only)]
    V, F = load_mesh(run, o.mesh)
    keep = torch.as_tensor(~own_faces(V, F, ob, run, o.mesh), device=DEV)
    Vt = torch.as_tensor(V, device=DEV); Ft = torch.as_tensor(F.astype(np.int64), device=DEV)
    term = torch.cat([Vt[Ft[keep]].mean(1), Vt[torch.unique(Ft[keep])]])
    del Vt, Ft
    import config
    from ultralytics import SAM
    sam = SAM(config.SAM_MODEL)
    neg = np.array(ob.get("neg", []), np.float64).reshape(-1, 3)
    env = np.concatenate([shape_corners(s) for s in ob["env"]])
    ymid = float(np.mean([p[1] for q in ob["parts"] for p in q["pos"]]))
    rows, tiles = [], []
    for k, c in enumerate(sel):
        n = c["name"]; W, H = c["w"], c["h"]
        u, v, z, dist = project(torch.as_tensor(env, dtype=torch.float32), c)
        if (z <= 0.05).any():
            continue
        pxm = c["fx"] / float(dist.mean())
        if pxm < o.min_pxm:
            continue
        pad = 0.8 * pxm
        x0, y0 = int(max(0, float(u.min()) - pad)), int(max(0, float(v.min()) - pad))
        x1, y1 = int(min(W, float(u.max()) + pad)), int(min(H, float(v.max()) + pad))
        hide = [s_ for s_ in ob.get("hide", []) if applies(s_, n, c["C"], ymid)]
        im = cv2.imdecode(np.fromfile(str(BA / "dense/images" / n), np.uint8), cv2.IMREAD_COLOR)
        if im is None or x1 - x0 < 32 or y1 - y0 < 24:
            continue
        cim = im[y0:y1, x0:x1]; crop = (x0, y0, x1, y1)
        sc = min(1.0, (1 / 0.04) / pxm); zt = depth_map(term, c, [float(a) for a in crop], sc)

        def seen(P, tol):
            vis, uu, vv, _ = visible(torch.as_tensor(P, dtype=torch.float32, device=DEV), c, zt, [float(a) for a in crop], sc, tol=tol)
            return vis.cpu().numpy() & ~hidden_by(P, c["C"], hide), uu.cpu().numpy() - x0, vv.cpu().numpy() - y0

        jobs, skip = [], []
        nv, nu, nvv = seen(neg, 0.25) if len(neg) else (np.zeros(0, bool),) * 3
        nv = nv & ~hidden_by(neg, c["C"], [q for q in ob["parts"] if "prism" not in q] + ob["env"][:1])         # not behind the object itself
        for q in ob["parts"]:
            P = np.array(q["pos"], np.float64); vis, pu, pv = seen(P, 0.45)
            if not vis.any() or not applies(q, n, c["C"], ymid):
                skip.append(q); continue
            sil = silhouette(q, c, crop, 1.0, grow=o.grow)
            ys, xs = np.nonzero(silhouette(q, c, crop, 1.0, grow=0.05))
            if sil is None or not len(xs):
                skip.append(q); continue
            nn = [i for i in np.flatnonzero(nv) if xs.min() <= nu[i] <= xs.max() and ys.min() <= nvv[i] <= ys.max()]
            pts = [[float(pu[i]), float(pv[i])] for i in np.flatnonzero(vis)] + [[float(nu[i]), float(nvv[i])] for i in nn]
            jobs.append((q, sil > 0, [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())], pts, [1] * int(vis.sum()) + [0] * len(nn)))
        full = np.zeros((H, W), np.uint8)
        obj = np.zeros(cim.shape[:2], bool); unk = np.zeros(cim.shape[:2], bool); note = []
        if jobs:
            mx = max(len(j[3]) for j in jobs)
            pts = [j[3] + [[0.0, 0.0]] * (mx - len(j[3])) for j in jobs]; lab = [j[4] + [-1] * (mx - len(j[4])) for j in jobs]
            res = sam(np.ascontiguousarray(cim), bboxes=[j[2] for j in jobs], points=pts, labels=lab, conf=0.01, verbose=False)[0]
            ms = {}                                                                       # SAM drops weak answers: cls says which prompt
            if res.masks is not None:
                for a_, k_ in zip(res.masks.data.cpu().numpy() > 0.5, res.boxes.cls.cpu().numpy().astype(int)):
                    ms[k_] = a_
            for i, (q, sil, _, _, _) in enumerate(jobs):
                m = ms.get(i, np.zeros(cim.shape[:2], bool))
                if m.shape != cim.shape[:2]:
                    m = cv2.resize(m.astype(np.uint8), (cim.shape[1], cim.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                a = m.sum(); leak = 1 - (m & sil).sum() / max(a, 1); fill = (m & sil).sum() / max(sil.sum(), 1)
                bad = a == 0 or leak > o.leak or fill < 0.12
                note.append(f"{q['name']} {'BAD ' if bad else ''}{leak:.2f}/{fill:.2f}")
                rows.append(dict(photo=n, part=q["name"], ok=int(not bad), leak=round(float(leak), 3), fill=round(float(fill), 3), px_per_m=round(pxm, 1)))
                if bad:
                    unk |= sil
                else:
                    obj |= m & sil
        for q in skip:
            sil = silhouette(q, c, crop, 1.0, grow=o.grow)
            if sil is not None:
                unk |= sil > 0
        # the boat is blue, the crane white: blue pixels are never crane
        lab_ = cv2.cvtColor(cv2.GaussianBlur(cim, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.int16)
        if obj.any():
            med = np.median(lab_[obj], 0); blue = (lab_[..., 2] < med[2] - o.blue) & (lab_[..., 0] < med[0])
            unk |= obj & blue; obj &= ~blue
        obj = tidy(obj, max(12, 0.015 * pxm * pxm))
        for q in ob.get("core", []):                                                      # the object for certain: never background
            sil = silhouette(q, c, crop, 1.0)
            if sil is not None:
                unk |= (sil > 0) & ~obj
        m = np.where(obj, 255, np.where(unk, 110, 0)).astype(np.uint8)
        full[y0:y1, x0:x1] = m
        cv2.imwrite(str(md / (n + ".png")), full)
        t = cim.copy(); t[obj] = (0.6 * t[obj] + 0.4 * np.array([40, 40, 255])).astype(np.uint8); g = unk & ~obj
        t[g] = (0.7 * t[g] + 0.3 * np.array([0, 220, 220])).astype(np.uint8)
        s_ = o.tile / t.shape[1]; t = cv2.resize(t, None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA if s_ < 1 else cv2.INTER_CUBIC)
        cs, _ = cv2.findContours((cv2.resize(obj.astype(np.uint8) * 255, (t.shape[1], t.shape[0]), interpolation=cv2.INTER_LINEAR) >= 128).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(t, cs, -1, (0, 255, 0), 1, cv2.LINE_AA)
        for _, _, _, pp, ll in jobs:
            for (a, b), l in zip(pp, ll):
                cv2.drawMarker(t, (int(a * s_), int(b * s_)), (0, 255, 0) if l else (255, 0, 255), cv2.MARKER_CROSS if l else cv2.MARKER_TILTED_CROSS, 8, 1)
        for cc, w_ in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(t, f"{n[:44]} {pxm:.0f}px/m", (3, 12), 0, 0.38, cc, w_, cv2.LINE_AA); cv2.putText(t, "; ".join(note)[:int(o.tile / 5.2)], (3, 24), 0, 0.32, cc, w_, cv2.LINE_AA)
        tiles.append(t)
        if (k + 1) % 50 == 0:
            log(f"{k + 1}/{len(sel)}")
    with open(md / "parts.csv", "a" if only else "w", newline="", encoding="utf-8") as f_:
        w_ = csv.DictWriter(f_, fieldnames=["photo", "part", "ok", "leak", "fill", "px_per_m"]); w_.writeheader(); w_.writerows(rows)
    for q in ob["parts"]:
        r_ = [r for r in rows if r["part"] == q["name"]]
        log(f"{q['name']:12s} masked in {sum(r['ok'] for r in r_)} of {len(r_)} photos where it is visible")
    cols, per = max(1, 1600 // o.tile), 8 * max(1, 1600 // o.tile)
    for k in range(0, len(tiles), per):
        part = tiles[k:k + per]; rr = []
        for i in range(0, len(part), cols):
            r_ = part[i:i + cols]; h_ = max(t.shape[0] for t in r_)
            r_ = [cv2.copyMakeBorder(t, 0, h_ - t.shape[0] + 3, 0, 3, cv2.BORDER_CONSTANT, value=(40,) * 3) for t in r_]
            r_ += [np.full((h_ + 3, o.tile + 3, 3), 40, np.uint8)] * (cols - len(r_)); rr.append(np.hstack(r_))
        f_ = d / "sheets" / f"parts{'_' + o.tag if o.tag else ''}_{k // per}.jpg"
        cv2.imwrite(str(f_), np.vstack(rr), [cv2.IMWRITE_JPEG_QUALITY, 88]); log(f"wrote {f_}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "sam", "parts"])
    ap.add_argument("name")
    ap.add_argument("--run", default="work-rs-data2/shipsdf/run31")
    ap.add_argument("--mesh", default="sdf_recess7_obj")
    ap.add_argument("--min-px", type=float, default=40, help="smallest object box size in the photo (px)")
    ap.add_argument("--min-vis", type=float, default=0.3, help="sam: smallest share of the blob not hidden behind the ship")
    ap.add_argument("--only", help="sam: comma list of photo names")
    ap.add_argument("--sheet-only", action="store_true", help="sam: only redraw the review sheets from the saved masks")
    ap.add_argument("--tag", default="", help="sam: sheet name tag")
    ap.add_argument("--align", help="parts: align.json of tools_object_align.py (cameras corrected at the object)")
    ap.add_argument("--masks", default="masks_parts", help="parts: folder for the masks")
    ap.add_argument("--grow", type=float, default=0.22, help="parts: m around a part's outline where its mask may lie")
    ap.add_argument("--leak", type=float, default=0.45, help="parts: largest share of a part's SAM mask outside its outline")
    ap.add_argument("--blue", type=float, default=14, help="parts: Lab b this far below the object's median is not the object")
    ap.add_argument("--min-pxm", type=float, default=10)
    ap.add_argument("--tile", type=int, default=530, help="parts: width of a sheet tile")
    o = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.25)
    if o.cmd == "scan":
        scan(o)
    elif o.cmd == "sam":
        sam_masks(o)
    elif o.cmd == "parts":
        part_masks(o)


if __name__ == "__main__":
    main()
