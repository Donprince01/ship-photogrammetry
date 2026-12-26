"""Photo texture for a ShipSDF mesh (2026-12-20).

So far the mesh colours were the network's colour per vertex: one colour per ~12 cm. This bakes a texture atlas from the
photos instead (default 1.5 cm per texel):
  1. charts: every face goes to one of six box-projection directions (largest normal component, smoothed over the
     neighbours; never a direction its normal points less than 65 deg away from, so every chart projects one-to-one);
     connected faces with the same direction form a chart, projected orthographically and shelf-packed into pages.
  2. every texel's 3D point (BA frame, the bent mesh = the photos' frame) is looked up in every usable photo (the run's
     photos minus dropped / distrusted ones): inside the frame, facing the camera, inside the photo's ship mask (eroded),
     not hidden behind the mesh (point-splat depth map per photo), using the run's learned per-photo rotation.
     Score = pixels per metre on the surface (focal / distance * cos) * photo weight (distrust, video frames 0.7).
     The best --k samples per texel are kept.
  3. per-photo colour correction (one contrast gain from the brightness spread, a white balance per channel limited to
     -13/+15 %, offsets: matched to the blended texture over the photo's texels, three rounds, average correction kept
     at none), then the kept samples are blended (weights score^2; samples far from the others are down-weighted).
     A texel keeps at most one sample per video scene (consecutive frames are near-duplicates).
     Texels no photo sees keep the network colour. Empty texels around the charts are filled outward (no seams).
  0. photos whose camera is misplaced are left out (2026-12-20): if at least half of a photo's own clicked control points (3 or more in the frame) are hidden behind
     the mesh as seen from its camera, by a median of more than --hidden-gap m, the solved camera looks through the ship
     at what the photo shows. Two on-board photos of the aft deck were solved 44 m too far forward, above the bridge, and
     painted the aft deck onto the compass deck and the mast. The BA had given them telephoto focal lengths (75-80 mm-eq;
     as asked); --cam-override takes poses re-solved at a normal focal length
     (work-rs-data2/shipsdf/cam_override_ondeck.py), and with those they pass the check and paint the aft deck.
Writes <run>/tex/<prefix>_p<k>.jpg, <run>/tex/<prefix>.json (layout and statistics) and for Rhino one binary per page
of the straight mesh: <run>/rhino/<prefix>_p<k>.bin (int32 nv, nf; float32 xyz mm, uv, normal; int32 faces).

usage: PYTHONPATH=. python tools_shipsdf_texture.py <ba> <run-dir> [--mesh sdf_recess] [--texel 0.015] [--page 8192]
         [--k 4] [--trust work-rs-data2/shipsdf/photo_trust_ba12_v4.txt] [--box x0,x1,y0,y1,z0,z1] [--gpu-frac 0.45]
         [--prefix name] [--tf work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json]
"""
import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn

from tools_sil_eval import read_cameras, read_obj

DEV = "cuda"
DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float64)
PLANE = {0: (1, 2), 1: (1, 2), 2: (0, 2), 3: (0, 2), 4: (0, 1), 5: (0, 1)}      # projected coordinates per direction
VIDEO = re.compile(r"_s\d{3}_\d{4}\.jpg$", re.I)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-12)[:, None], 0.5 * a


def vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])     # area weighted
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], n)
    L = np.linalg.norm(vn, axis=1)
    vn[L < 1e-12] = (0, 0, 1)                    # only degenerate faces around it: any unit normal (Rhino needs unit normals)
    return vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None]


def face_adjacency(F):
    nv = int(F.max()) + 1
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    fid = np.tile(np.arange(len(F)), 3)
    key = E[:, 0].astype(np.int64) * nv + E[:, 1]
    o = np.argsort(key, kind="stable"); key, fid = key[o], fid[o]
    same = key[1:] == key[:-1]
    return np.c_[fid[:-1][same], fid[1:][same]]


def chart_labels(N, A, iters=4):
    comp = N @ DIRS.T                                          # normal component along each direction
    S = torch.as_tensor(np.clip(comp, 0, None) ** 2, dtype=torch.float32, device=DEV)
    a, b = (torch.as_tensor(A[:, k], device=DEV) for k in (0, 1))
    for _ in range(iters):                                      # smooth the direction scores over neighbouring faces
        T = S.clone(); T.index_add_(0, a, S[b]); T.index_add_(0, b, S[a])
        S = T / T.sum(1, keepdim=True).clamp(min=1e-9)
    lab = S.argmax(1).cpu().numpy()
    own = np.argmax(comp, 1)
    bad = np.take_along_axis(comp, lab[:, None], 1)[:, 0] < 0.42     # > 65 deg off: keep the face's own direction
    lab[bad] = own[bad]
    return lab


def components(nf, A, lab):
    keep = lab[A[:, 0]] == lab[A[:, 1]]
    a = torch.as_tensor(A[keep, 0], device=DEV); b = torch.as_tensor(A[keep, 1], device=DEV)
    comp = torch.arange(nf, device=DEV)
    for _ in range(10000):
        m = torch.minimum(comp[a], comp[b])
        new = comp.clone()
        new.scatter_reduce_(0, a, m, reduce="amin"); new.scatter_reduce_(0, b, m, reduce="amin")
        for _ in range(8):
            new = new[new]
        if torch.equal(new, comp):
            break
        comp = new
    return torch.unique(comp, return_inverse=True)[1].cpu().numpy()


def pack(sizes, page, page_h=0):
    """shelf packing of (w, h) rectangles into pages of page (wide) x page_h (high); returns (page, x, y) per rectangle"""
    page_h = page_h or page
    order = np.lexsort((-sizes[:, 0], -sizes[:, 1]))
    pos = np.zeros((len(sizes), 3), np.int64)
    pg, x, y, row_h = 0, 0, 0, 0
    for i in order:
        w, h = sizes[i]
        if w > page or h > page_h:
            raise ValueError(f"chart {w}x{h} texels does not fit a {page} page: use a bigger --texel")
        if x + w > page:
            x, y, row_h = 0, y + row_h, 0
        if y + h > page_h:
            pg, x, y, row_h = pg + 1, 0, 0, 0
        pos[i] = (pg, x, y); x += w; row_h = max(row_h, h)
    return pos


def raster(T, page, page_h=0):
    """face id per texel of one page (-1 empty). T: (nf, 3, 2) texel coordinates of the page's faces (torch)"""
    page_h = page_h or page
    fid = torch.full((page * page_h,), -1, dtype=torch.int32, device=DEV)
    lo = T.min(1).values.floor(); hi = T.max(1).values.ceil()
    size = (hi - lo).max(1).values
    ids = torch.arange(len(T), device=DEV)
    for W in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):          # up to 30 m at 1.5 cm (RealityScan's deck triangles are up to 9 m)
        sel = (size <= W) & (size > (W // 2 if W > 4 else -1))
        if not sel.any():
            continue
        g = torch.stack(torch.meshgrid(torch.arange(W, device=DEV), torch.arange(W, device=DEV), indexing="xy"), -1).reshape(-1, 2)
        for c0 in range(0, int(sel.sum()), max(1, 2 ** 24 // (W * W))):
            f = ids[sel][c0:c0 + max(1, 2 ** 24 // (W * W))]
            P = lo[f][:, None, :] + g[None].float() + 0.5                        # texel centres (nf, W*W, 2)
            a, b, c = T[f, 0][:, None], T[f, 1][:, None], T[f, 2][:, None]
            den = (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
            l1 = ((P[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (P[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])) / den
            l2 = ((b[..., 0] - a[..., 0]) * (P[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (P[..., 0] - a[..., 0])) / den
            inside = (l1 >= -1e-4) & (l2 >= -1e-4) & (l1 + l2 <= 1 + 1e-4) & (den.abs() > 1e-9)
            inside &= (P[..., 0] < page) & (P[..., 1] < page_h) & (P[..., 0] >= 0) & (P[..., 1] >= 0)
            k = (P[..., 1].long() * page + P[..., 0].long())[inside]
            fid[k] = f[:, None].expand(-1, W * W)[inside].int()
    return fid


def bary(T, f, px, py):
    a, b, c = T[f, 0], T[f, 1], T[f, 2]
    den = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    l1 = ((px - a[:, 0]) * (c[:, 1] - a[:, 1]) - (py - a[:, 1]) * (c[:, 0] - a[:, 0])) / den
    l2 = ((b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (b[:, 1] - a[:, 1]) * (px - a[:, 0])) / den
    l1, l2 = l1.clamp(0, 1), l2.clamp(0, 1)
    s = (l1 + l2).clamp(min=1.0)
    l1, l2 = l1 / s, l2 / s
    return torch.stack([1 - l1 - l2, l1, l2], 1)


def project(X, cam):
    d = X - cam["C"]
    dist = d.norm(dim=1).clamp(min=1e-6)
    dn = d / dist[:, None]
    dc = dn - torch.cross(cam["w"].expand_as(dn), dn, dim=1)      # undo the run's small per-photo rotation
    q = dc @ cam["R"].T
    z = q[:, 2]
    zc = z.clamp(min=1e-6)
    return cam["fx"] * q[:, 0] / zc + cam["cx"], cam["fy"] * q[:, 1] / zc + cam["cy"], z, dist


def seg_box(C, P, lo, hi):
    """segments C -> P (n,3) that pass through the axis-aligned box lo-hi (slab test)"""
    d = P - C
    d = torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    t1 = (lo - C) / d; t2 = (hi - C) / d
    tmin = torch.minimum(t1, t2).amax(1); tmax = torch.maximum(t1, t2).amin(1)
    return (tmax >= tmin) & (tmax >= 0) & (tmin <= 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ba"); ap.add_argument("run")
    ap.add_argument("--mesh", default="sdf_recess"); ap.add_argument("--texel", type=float, default=0.015)
    ap.add_argument("--page", type=int, default=8192); ap.add_argument("--page-h", type=int, default=0, help="page height (default = --page)")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--trust", default="work-rs-data2/shipsdf/photo_trust_ba12_v4.txt")
    ap.add_argument("--box"); ap.add_argument("--gpu-frac", type=float, default=0.45); ap.add_argument("--prefix")
    ap.add_argument("--tf", default="work-rs-data2/control-mesh-ba12/rhino/ba12_to_rhino.json")
    ap.add_argument("--pad", type=int, default=3); ap.add_argument("--min-cos", type=float, default=0.2)
    ap.add_argument("--erode", type=int, default=6, help="mask erosion in full-res pixels (masks are grown ~4 px)")
    ap.add_argument("--debug-box", help="[label:]x0,x1,y0,y1,z0,z1 (BA frame), several separated by ';': print which photos "
                    "supply the texels in each box")
    ap.add_argument("--debug-n", type=int, default=25, help="photos listed per debug box")
    ap.add_argument("--debug-only", action="store_true", help="stop after the debug-box report (no texture written)")
    ap.add_argument("--clicks", default="work-rs-data2/points_tool/clicks_manual.csv",
                    help="the user's control point clicks (photo path, point, u, v); 'none' = no misplaced-camera check")
    ap.add_argument("--cp-override", default="work-rs-data2/shipsdf/cp_overrides_20261219b.csv", help="control point positions over ba-points.csv")
    ap.add_argument("--hidden-gap", type=float, default=1.5, help="median depth (m) behind the mesh of a photo's hidden clicked points to leave it out")
    ap.add_argument("--cam-override", default="work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json",
                    help="json name -> R, t, fx, fy, cx, cy replacing the BA pose (on-deck photos the BA solved as telephoto); 'none' = off")
    ap.add_argument("--align", help="json name -> {kind, M (2x3), med_before_px, med_after_px}: per-photo image correction fitted to the "
                    "user's control-point clicks (click - projection = M [(u-W/2)/W, (v-H/2)/W, 1]); photos are sampled where they "
                    "really show a point. 2026-12-20, user: textures off = wrong cameras")
    ap.add_argument("--align-drop-px", type=float, default=40.0, help="leave out photos whose clicks are further off than this (median px)")
    ap.add_argument("--align-max-after", type=float, default=12.0, help="leave out photos the correction cannot fit better than this (median px)")
    ap.add_argument("--align-max-cm", type=float, default=30.0, help="... or whose corrected miss is still more than this at the ship (cm)")
    ap.add_argument("--through", help="npz of tools_ship_through.py: pixels that show the background straight through the ship are not painted")
    ap.add_argument("--tex-exclude", help="json name -> list of polygons (image pixels): foreground the mesh lacks, not painted "
                    "(e.g. the raised towing pins in 5_Turva_TM)")
    ap.add_argument("--wpow", type=float, default=2.0, help="blend weight = score ** wpow (higher: the best photo dominates, less smear)")
    ap.add_argument("--cell", type=float, default=0.08, help="depth-map cell and tolerance (m) of the hidden-surface test; finer meshes stand 0.03")
    ap.add_argument("--faces", help="a:b (as in Python, -5000: = the last 5000): texture only these faces of the mesh; the others still hide "
                    "what is behind them (a pasted object and the ship get their own textures)")
    ap.add_argument("--object", help="texture an object run's mesh with the cameras corrected at the object (work-rs-data2/objects/<name>/"
                    "align.json, only those photos) and only through the object's own masks; no click checks")
    ap.add_argument("--object-align", default="align.json"); ap.add_argument("--object-masks", default="masks_parts")
    ap.add_argument("--not-objects", help="comma list of object runs: their own pixels (--object-masks, else masks_parts, else masks; grown 5 px) never paint this mesh; where the masks are "
                    "unsure, only what stands in front of the pasted object (faces outside --faces) is painted, "
                    "so a crane does not leave its picture on the deck and walls behind it")
    ap.add_argument("--even-sides", action="store_true", help="give the white paint of both hull sides the same neutral tone")
    ap.add_argument("--mesh-file", help="an .obj elsewhere (BA frame; <name>_straight.obj and <name>_colors.npy next to it) instead of <run>/<mesh>.obj")
    o = ap.parse_args()
    if o.object:
        o.clicks, o.cam_override, o.align, o.tex_exclude = "none", "none", None, None
    torch.cuda.set_per_process_memory_fraction(o.gpu_frac)
    run, ba = Path(o.run), Path(o.ba)
    prefix = o.prefix or f"{run.name}_{o.mesh}_tex_{time.strftime('%Y%m%d_%H%M')}"
    (run / "tex").mkdir(exist_ok=True); (run / "rhino").mkdir(exist_ok=True)
    t0 = time.time()

    # ---------------------------------------------------------------- mesh
    stem = Path(o.mesh_file).with_suffix("") if o.mesh_file else run / o.mesh
    V, F = read_obj(f"{stem}.obj")
    V2, F2 = read_obj(f"{stem}_straight.obj") if Path(f"{stem}_straight.obj").is_file() else (V, F)
    assert len(V2) == len(V) and len(F2) == len(F)
    rgb = np.load(f"{stem}_colors.npy")
    V_all, F_all = V, F                                                 # everything hides what is behind it
    if o.faces:
        a, b = (int(v) if v else None for v in o.faces.split(":")); F = F[a:b]
        u, inv = np.unique(F, return_inverse=True); V, V2, rgb, F = V[u], V2[u], rgb[u], inv.reshape(-1, 3)
        log(f"--faces {o.faces}: {len(F)} of {len(F_all)} faces get a texture")
    if o.box:
        b = np.array([float(v) for v in o.box.split(",")])
        inb = ((V >= b[[0, 2, 4]]) & (V <= b[[1, 3, 5]])).all(1)
        F = F[inb[F].all(1)]
        u, inv = np.unique(F, return_inverse=True)
        V, V2, rgb, F = V[u], V2[u], rgb[u], inv.reshape(-1, 3)
    N, area = face_normals(V, F)
    log(f"mesh {len(V)} vertices, {len(F)} faces, {area.sum():.0f} m2")

    # ---------------------------------------------------------------- charts and atlas
    A = face_adjacency(F)
    lab = chart_labels(N, A)
    comp = components(len(F), A, lab)
    nch = int(comp.max()) + 1
    clab = np.zeros(nch, np.int64); clab[comp] = lab
    key = comp.astype(np.int64)[:, None] * len(V) + F                  # one vertex copy per chart
    uk, vinv = np.unique(key.ravel(), return_inverse=True)
    Fd = vinv.reshape(-1, 3)
    vsrc = (uk % len(V)).astype(np.int64); vch = (uk // len(V)).astype(np.int64)
    pl = np.array([PLANE[int(l)] for l in range(6)])
    P2 = np.take_along_axis(V[vsrc], pl[clab[vch]], 1) / o.texel        # projected coordinates in texels
    lo = np.full((nch, 2), np.inf); hi = np.full((nch, 2), -np.inf)
    np.minimum.at(lo, vch, P2); np.maximum.at(hi, vch, P2)
    sizes = (np.ceil(hi - lo) + 2 * o.pad).astype(np.int64)
    pos = pack(sizes, o.page, o.page_h)
    UV = P2 - lo[vch] + o.pad + pos[vch, 1:]                           # texel coordinates on the chart's page
    fpage = pos[comp, 0]
    npages = int(pos[:, 0].max()) + 1
    used_h = [int((pos[pos[:, 0] == p, 2] + sizes[pos[:, 0] == p, 1]).max()) for p in range(npages)]
    nsmall = int((np.bincount(comp) <= 2).sum())
    log(f"{nch} charts ({nsmall} of 1-2 faces), {npages} page(s) of {o.page}, used height {used_h}; "
        f"{len(uk)} vertex copies ({len(uk) / len(V):.2f} per vertex)")

    # ---------------------------------------------------------------- texels: face, barycentric, 3D point
    Vt = torch.as_tensor(V, dtype=torch.float32, device=DEV)
    Nt = torch.as_tensor(N, dtype=torch.float32, device=DEV)
    rgbt = torch.as_tensor(rgb, dtype=torch.float32, device=DEV) / 255
    Ft = torch.as_tensor(F, device=DEV)
    tex_f, tex_p, tex_xy = [], [], []
    for p in range(npages):
        fs = np.flatnonzero(fpage == p)
        T = torch.as_tensor(UV[Fd[fs]], dtype=torch.float32, device=DEV)   # (nf_p, 3, 2)
        fid = raster(T, o.page, o.page_h)
        k = torch.nonzero(fid >= 0)[:, 0]
        tex_f.append(torch.as_tensor(fs, device=DEV)[fid[k].long()]); tex_p.append(torch.full_like(k, p))
        tex_xy.append(torch.stack([k % o.page, k // o.page], 1))
        del fid, T
    tf = torch.cat(tex_f); tp = torch.cat(tex_p); txy = torch.cat(tex_xy)
    Tall = torch.as_tensor(UV[Fd], dtype=torch.float32, device=DEV)
    bc = torch.empty((len(tf), 3), device=DEV)
    for c0 in range(0, len(tf), 1 << 22):
        s_ = slice(c0, c0 + (1 << 22))
        bc[s_] = bary(Tall, tf[s_], txy[s_, 0].float() + 0.5, txy[s_, 1].float() + 0.5)
    X = (bc[:, :, None] * Vt[Ft[tf]]).sum(1)
    Xn = Nt[tf]
    net = (bc[:, :, None] * rgbt[Ft[tf]]).sum(1)                         # network colour per texel (fallback, reference)
    del Tall
    nt = len(tf)
    log(f"{nt / 1e6:.1f} M texels on the surface")

    # texels sorted by chart (contiguous ranges, for culling per photo)
    order = torch.argsort(torch.as_tensor(comp, device=DEV)[tf])
    tf, tp, txy, bc, X, Xn, net = (a[order] for a in (tf, tp, txy, bc, X, Xn, net))
    tcomp = torch.as_tensor(comp, device=DEV)[tf]
    starts = torch.searchsorted(tcomp, torch.arange(nch + 1, device=DEV)).cpu().numpy()
    cl_lo = np.full((nch, 3), np.inf); cl_hi = np.full((nch, 3), -np.inf)
    np.minimum.at(cl_lo, comp, V[F].min(1)); np.maximum.at(cl_hi, comp, V[F].max(1))

    # ---------------------------------------------------------------- photos
    ck = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    drop = set(n for n, d in zip(ck["names"], ck.get("drop", [False] * len(ck["names"]))) if d)
    distrust = {}
    if o.trust and Path(o.trust).is_file():
        for l in open(o.trust, encoding="utf-8"):
            if "\t" in l:
                try:
                    distrust[l.split("\t")[0]] = float(l.split("\t")[1])
                except ValueError:
                    pass
    corr = {}
    if (run / "camera_corrections.csv").is_file():
        for l in list(open(run / "camera_corrections.csv", encoding="utf-8"))[1:]:
            f_ = l.strip().split(",")
            corr[f_[0]] = np.array([float(v) for v in f_[1:4]]) * 1e-3
    cams = [c for c in read_cameras(ba) if c["name"] in set(ck["names"]) - drop and distrust.get(c["name"], 0.0) <= 0.6]
    log(f"{len(cams)} photos usable ({len(drop)} dropped by the run, distrust > 0.6 left out)")
    if o.object:
        import tools_object_masks as M
        d_ob, ob_ = M.load_object(o.object); out_ob = set()
        if (d_ob / "drop_texture.txt").is_file():
            out_ob = {l.strip() for l in open(d_ob / "drop_texture.txt", encoding="utf-8") if l.strip() and not l.startswith("#")}
        cams = [c for c in M.cameras(run, align=d_ob / o.object_align)[0] if c["name"] not in out_ob and (d_ob / o.object_masks / (c["name"] + ".png")).is_file()]
        corr = {c["name"]: np.asarray(c["rot"], np.float64) for c in cams}
        log(f"object {o.object}: {len(cams)} photos with a camera corrected at the object, seen through {o.object_masks}")
    tex_exclude = {}
    if o.cam_override and o.cam_override.lower() != "none" and Path(o.cam_override).is_file():
        ov = json.load(open(o.cam_override, encoding="utf-8"))
        tex_exclude = {k: v["tex_exclude"] for k, v in ov.items() if v.get("tex_exclude")}
        for c in cams:
            if c["name"] in ov:
                e = ov[c["name"]]
                c.update(R=np.array(e["R"], dtype=np.float64), t=np.array(e["t"], dtype=np.float64),
                         fx=float(e["fx"]), fy=float(e["fy"]), cx=float(e["cx"]), cy=float(e["cy"]))
                log(f"pose of {c['name']} from {o.cam_override}: {e.get('focal_mm_eq')} mm-eq, camera {e.get('camera')}")
    ex_boxes = []
    thr = None
    if o.through:
        thr = np.load(o.through); thr = {k: thr[k] for k in ("names", "shape", "open_start", "open_n", "open_idx")}; thr["ix"] = {str(n): j for j, n in enumerate(thr["names"])}
        log(f"{o.through}: {int((thr['open_n'] > 0).sum())} photos look through the ship somewhere, {int(thr['open_n'].sum())} such pixels are not painted")
    if o.tex_exclude:
        for k, v in json.load(open(o.tex_exclude, encoding="utf-8")).items():
            if k == "boxes":            # objects the mesh lacks: no photo paints through them, except where they are known absent
                for b in v:
                    ex_boxes.append(dict(label=b.get("label", "box"), lo=torch.tensor(b["lo"], dtype=torch.float32, device=DEV),
                                         hi=torch.tensor(b["hi"], dtype=torch.float32, device=DEV), exc=set(b.get("except", ())), n={}))
                    log(f"{o.tex_exclude}: {ex_boxes[-1]['label']}: box {b['lo']} - {b['hi']} masked in every photo but "
                        f"{len(ex_boxes[-1]['exc'])} ({', '.join(sorted(ex_boxes[-1]['exc']))})")
            elif not k.startswith("_"):
                tex_exclude[k] = list(tex_exclude.get(k, [])) + list(v)
    align = {}
    if o.align:
        al = json.load(open(o.align, encoding="utf-8"))
        keep, out_ = [], []
        for c in cams:
            a = al.get(c["name"])
            if a is not None and (a["med_before_px"] > o.align_drop_px or a["med_after_px"] > o.align_max_after
                                  or a.get("cm_after", 0) > o.align_max_cm):
                out_.append((c["name"], a["med_before_px"], a["med_after_px"])); continue
            if a is not None:            # correction capped at 2x the clicks' median miss + 10 px
                align[c["name"]] = (np.array(a["M"], np.float64), 2.0 * a["med_before_px"] + 10.0)
            keep.append(c)
        cams = keep
        log(f"--align {o.align}: {len(align)} photos corrected to their clicks, {len(out_)} left out (clicks > {o.align_drop_px} px off "
            f"or fit worse than {o.align_max_after} px / {o.align_max_cm} cm): " + ", ".join(f"{n} ({b:.0f}->{a_:.1f} px)" for n, b, a_ in out_[:40]))
    # the user's clicks per photo and the control points' positions (misplaced-camera check)
    clicks, cps = {}, {}
    if o.clicks and o.clicks.lower() != "none" and Path(o.clicks).is_file():
        import csv, ntpath
        for row in csv.reader(open(o.clicks, encoding="utf-8")):
            if len(row) >= 4 and row[1].startswith("point"):
                clicks.setdefault(ntpath.basename(row[0]), set()).add(row[1])
        for f_, k in ((ba / "ba-points.csv", None), (Path(o.cp_override), None)):
            if f_.is_file():
                for r in csv.DictReader(open(f_, encoding="utf-8")):
                    if r.get("x") not in (None, "", "nan"):
                        cps[r["point"]] = [float(r[a]) for a in "xyz"]
    hidden_out = []
    K = o.k
    best_s = torch.zeros((nt, K), device=DEV)
    best_c = torch.zeros((nt, K, 3), dtype=torch.uint8, device=DEV)
    best_i = torch.full((nt, K), -1, dtype=torch.int16, device=DEV)
    # frames of one video scene are near-duplicates: a texel keeps at most one sample per scene (more independent views)
    groups = {}
    gid = [groups.setdefault((re.match(r"(.+_s\d{3})_\d{4}\.jpg$", c["name"], re.I) or re.match(r"(.+)", c["name"])).group(1).casefold(),
                             len(groups)) for c in cams]
    best_g = torch.full((nt, K), -1, dtype=torch.int16, device=DEV)
    log(f"{len(groups)} independent sources (video scenes count once)")
    Fv = Vt[Ft]                                                           # splat points: vertices + face centroids
    splat = torch.as_tensor(np.concatenate([V_all, V_all[F_all].mean(1)]), dtype=torch.float32, device=DEV)
    obj_splat = None
    if o.not_objects and o.faces:                                          # the pasted objects = the faces that get no texture here
        rest = np.ones(len(F_all), bool); rest[slice(*(int(v) if v else None for v in o.faces.split(":")))] = False
        if rest.any(): obj_splat = torch.as_tensor(np.concatenate([V_all[np.unique(F_all[rest])], V_all[F_all[rest]].mean(1)]), dtype=torch.float32, device=DEV)
    kern = np.ones((2 * o.erode + 1, 2 * o.erode + 1), np.uint8)
    stats = []; not_n = {}
    for j, c in enumerate(cams):
        name = c["name"]
        C = -c["R"].T @ c["t"]
        cam = dict(C=torch.as_tensor(C, dtype=torch.float32, device=DEV), R=torch.as_tensor(c["R"], dtype=torch.float32, device=DEV),
                   w=torch.as_tensor(corr.get(name, np.zeros(3)), dtype=torch.float32, device=DEV),
                   fx=float(c["fx"]), fy=float(c["fy"]), cx=float(c["cx"]), cy=float(c["cy"]))
        W, H = c["w"], c["h"]
        # charts this photo can see: in front of the chart's direction and inside the frame
        corners = np.stack(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij"), -1).reshape(-1, 3)
        Pc = cl_lo[:, None, :] + corners[None] * (cl_hi - cl_lo)[:, None, :]          # (nch, 8, 3)
        d8 = Pc - C
        ax = clab // 2; sg = np.where(clab % 2 == 0, 1.0, -1.0)
        cpos = np.where(sg > 0, cl_lo[np.arange(nch), ax], cl_hi[np.arange(nch), ax])
        front = sg * (C[ax] - cpos) > 0
        q = d8 @ c["R"].T
        zq = q[..., 2]
        uq = np.where(zq > 0.1, c["fx"] * q[..., 0] / np.maximum(zq, 0.1) + c["cx"], np.nan)
        vq = np.where(zq > 0.1, c["fy"] * q[..., 1] / np.maximum(zq, 0.1) + c["cy"], np.nan)
        nfront = (zq > 0.1).sum(1)
        with np.errstate(all="ignore"):
            over = ~((np.nanmax(uq, 1) < 0) | (np.nanmin(uq, 1) > W) | (np.nanmax(vq, 1) < 0) | (np.nanmin(vq, 1) > H))
        inframe = ((nfront == 8) & over) | ((nfront > 0) & (nfront < 8))      # partly behind the camera: keep
        chv = torch.as_tensor(front & inframe, device=DEV)
        if not chv.any():
            continue
        idx = torch.nonzero(chv[tcomp])[:, 0]
        if len(idx) == 0:
            continue
        im = cv2.imdecode(np.fromfile(str(ba / "dense/images" / name), np.uint8), cv2.IMREAD_COLOR)
        mk = cv2.imread(str(d_ob / o.object_masks / (name + ".png") if o.object else ba / "fusion-masks-orig" / (name + ".png")), cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None or im.shape[:2] != (H, W):
            continue
        mk = cv2.erode((mk >= 128).astype(np.uint8), kern)
        maybe = np.zeros(mk.shape, bool)
        for on in (o.not_objects.split(",") if o.not_objects else ()):
            for sub in dict.fromkeys((o.object_masks, "masks_parts", "masks")):
                om = cv2.imread(f"work-rs-data2/objects/{on}/{sub}/{name}.png", cv2.IMREAD_GRAYSCALE)
                if om is not None and om.shape == mk.shape:
                    grow = lambda b: cv2.dilate(b.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
                    if sub != "masks":                                       # the object itself is seen there
                        mk[grow(om >= 128)] = 0
                    maybe = maybe | grow(om >= 50)                           # it may be seen there: only what stands in front of it is painted
                    not_n[on] = not_n.get(on, 0) + 1
                    break
        if thr is not None and thr["ix"].get(name, -1) >= 0:      # sky seen through walkways, bars, cranes: not a colour of the ship
            j = thr["ix"][name]; a, n_, (h1, w1) = int(thr["open_start"][j]), int(thr["open_n"][j]), thr["shape"][j]
            if n_:
                sky = np.zeros(int(h1) * int(w1), np.uint8); sky[thr["open_idx"][a:a + n_]] = 1
                mk[cv2.resize(cv2.dilate(sky.reshape(int(h1), int(w1)), np.ones((3, 3), np.uint8)), (W, H), interpolation=cv2.INTER_NEAREST) > 0] = 0
        for poly in tex_exclude.get(name, ()):          # foreground the mesh lacks (railings, tarps, ropes): not painted
            cv2.fillPoly(mk, [np.round(np.array(poly, np.float64)).astype(np.int32)], 0)
        img = torch.as_tensor(im[:, :, ::-1].copy(), device=DEV).permute(2, 0, 1)[None].half()     # 1,3,H,W (RGB)
        mkt = torch.as_tensor(mk, device=DEV)
        # depth map (distance to camera) of the mesh, point splats at a resolution where the mesh spacing is ~1.5 px
        u_, v_, z_, dist_ = project(splat, cam)
        ok_ = (z_ > 0.1) & (u_ >= 0) & (u_ < W) & (v_ >= 0) & (v_ < H)
        if ok_.sum() < 100:
            continue
        dmed = float(dist_[ok_].median())
        sc = min(1.0, (1 / o.cell) / (cam["fx"] / dmed))
        Ws, Hs = max(8, int(W * sc)), max(8, int(H * sc))
        zb = torch.full((Hs * Ws,), 1e9, device=DEV)
        ii = (v_[ok_] * sc).long().clamp(0, Hs - 1) * Ws + (u_[ok_] * sc).long().clamp(0, Ws - 1)
        zb.scatter_reduce_(0, ii, dist_[ok_], reduce="amin")
        zb = -Fn.max_pool2d(-zb.view(1, 1, Hs, Ws), 3, 1, 1).view(-1)          # close 1-px gaps
        maybe_t = zo = None
        if maybe.any() and obj_splat is not None:       # the object's own nearest distance around each pixel (nothing near = 0: keep off)
            maybe_t = torch.as_tensor(maybe, device=DEV); uo, vo, zo_, do_ = project(obj_splat, cam)
            oo = (zo_ > 0.1) & (uo >= 0) & (uo < W) & (vo >= 0) & (vo < H); zo = torch.full((Hs * Ws,), 1e9, device=DEV)
            zo.scatter_reduce_(0, (vo[oo] * sc).long().clamp(0, Hs - 1) * Ws + (uo[oo] * sc).long().clamp(0, Ws - 1), do_[oo], reduce="amin")
            r_ = 2 * max(1, round(8 * sc)) + 1; zo = -Fn.max_pool2d(-zo.view(1, 1, Hs, Ws), r_, 1, r_ // 2).view(-1); zo[zo > 1e8] = 0
        elif maybe.any():
            mk[maybe] = 0; mkt = torch.as_tensor(mk, device=DEV)
        ks = [k for k in clicks.get(name, ()) if k in cps]
        if len(ks) >= 3:                       # misplaced camera: its own clicked points hidden far behind the mesh
            pu, pv, pz, pd = project(torch.tensor([cps[k] for k in ks], dtype=torch.float32, device=DEV), cam)
            inf = (pz > 0.1) & (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H)
            if int(inf.sum()) >= 3:
                zz = -Fn.max_pool2d(-zb.view(1, 1, Hs, Ws), 5, 1, 2).view(-1)   # nearest surface around the point
                gap = pd - zz[(pv * sc).long().clamp(0, Hs - 1) * Ws + (pu * sc).long().clamp(0, Ws - 1)]
                hid = inf & (gap > torch.clamp(0.03 * pd, min=0.6))
                if int(hid.sum()) * 2 >= int(inf.sum()) and float(gap[hid].median()) > o.hidden_gap:
                    C_ = np.round(C, 1).tolist()
                    hidden_out.append(dict(photo=name, hidden=int(hid.sum()), in_frame=int(inf.sum()),
                                           median_gap_m=round(float(gap[hid].median()), 1), camera=C_))
                    log(f"left out {name}: {int(hid.sum())}/{int(inf.sum())} of its clicked points hidden behind the mesh, "
                        f"median {float(gap[hid].median()):.1f} m (camera at {C_} is misplaced)")
                    del zb
                    continue
        wph =(1.0 - distrust.get(name, 0.0)) * (0.7 if VIDEO.search(name) else 1.0)
        Ma = torch.as_tensor(align[name][0], dtype=torch.float32, device=DEV) if name in align else None
        cap = align[name][1] if name in align else 0.0
        nv_ = 0
        for c0 in range(0, len(idx), 1 << 22):
            ti = idx[c0:c0 + (1 << 22)]
            x = X[ti]
            u, v, z, dist = project(x, cam)
            cos = ((cam["C"] - x) * Xn[ti]).sum(1) / dist
            ok = (z > 0.1) & (cos > o.min_cos) & (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)
            if not ok.any():
                continue
            ti, u, v, dist, cos = ti[ok], u[ok], v[ok], dist[ok], cos[ok]
            zi = (v * sc).long().clamp(0, Hs - 1) * Ws + (u * sc).long().clamp(0, Ws - 1)    # depth test: the solved camera
            if Ma is not None:                           # where the photo really shows the point (fitted to the clicks)
                xn = (u - W / 2) / W; yn = (v - H / 2) / W
                du = Ma[0, 0] * xn + Ma[0, 1] * yn + Ma[0, 2]; dv = Ma[1, 0] * xn + Ma[1, 1] * yn + Ma[1, 2]
                f_ = (cap / torch.sqrt(du * du + dv * dv).clamp(min=1e-6)).clamp(max=1.0)     # no wild extrapolation
                u = u + du * f_; v = v + dv * f_
                ok = (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)
                ti, u, v, dist, cos, zi = ti[ok], u[ok], v[ok], dist[ok], cos[ok], zi[ok]
            ok = mkt[v.long(), u.long()] > 0
            if maybe_t is not None:
                ok &= ~maybe_t[v.long(), u.long()] | (dist < zo[zi] - 0.10)
            ti, u, v, dist, cos, zi = ti[ok], u[ok], v[ok], dist[ok], cos[ok], zi[ok]
            pix_m = dist / (cam["fx"] * sc)
            tan_a = (torch.sqrt((1 - cos * cos).clamp(min=0)) / cos).clamp(max=5)
            ok = dist <= zb[zi] + o.cell + 1.5 * pix_m * tan_a
            ti, u, v, dist, cos = ti[ok], u[ok], v[ok], dist[ok], cos[ok]
            for bx in ex_boxes:                          # line of sight through an object the mesh lacks (raised towing pins)
                if name in bx["exc"] or len(ti) == 0:
                    continue
                hit = seg_box(cam["C"], X[ti], bx["lo"], bx["hi"])
                if hit.any():
                    bx["n"][name] = bx["n"].get(name, 0) + int(hit.sum())
                    ok = ~hit
                    ti, u, v, dist, cos = ti[ok], u[ok], v[ok], dist[ok], cos[ok]
            if len(ti) == 0:
                continue
            s = cam["fx"] * cos / dist * wph
            g = torch.stack([2 * u / W - 1, 2 * v / H - 1], 1)[None, None]
            col = Fn.grid_sample(img, g.half(), mode="bilinear", align_corners=False)[0, :, 0].T.float()   # (n, 3) 0..255
            colq = col.round().clamp(0, 255).to(torch.uint8)
            same = best_g[ti] == gid[j]
            has = same.any(1)
            if has.any():                                  # same scene already there: keep the better of the two
                t1 = ti[has]; slot = same[has].to(torch.uint8).argmax(1); s1 = s[has]
                bt = s1 > best_s[t1, slot]
                t1, slot = t1[bt], slot[bt]
                best_s[t1, slot] = s1[bt]; best_c[t1, slot] = colq[has][bt]; best_i[t1, slot] = j
            nh = ~has
            ti, s, colq = ti[nh], s[nh], colq[nh]
            S_ = torch.cat([best_s[ti], s[:, None]], 1)
            top, k_ = S_.topk(K, dim=1)
            Cc = torch.cat([best_c[ti], colq[:, None]], 1)
            Ii = torch.cat([best_i[ti], torch.full((len(ti), 1), j, dtype=torch.int16, device=DEV)], 1)
            Gg = torch.cat([best_g[ti], torch.full((len(ti), 1), gid[j], dtype=torch.int16, device=DEV)], 1)
            best_s[ti] = top
            best_c[ti] = Cc.gather(1, k_[..., None].expand(-1, -1, 3))
            best_i[ti] = Ii.gather(1, k_)
            best_g[ti] = Gg.gather(1, k_)
            nv_ += int(has.sum()) + len(ti)
        stats.append((name, nv_))
        if (j + 1) % 50 == 0:
            log(f"photo {j + 1}/{len(cams)}  texels with >=1 sample {(best_s[:, 0] > 0).float().mean() * 100:.1f} %")
        del img, mkt, zb
    log(f"photos done: {(best_s[:, 0] > 0).float().mean() * 100:.1f} % of texels seen" + "".join(f"; {k}'s own pixels left out in {v} photos" for k, v in not_n.items()))
    for bx in ex_boxes:
        top_ = sorted(bx["n"].items(), key=lambda kv: -kv[1])
        log(f"{bx['label']}: {sum(bx['n'].values())} samples through the box left out, {len(top_)} photos; most: " +
            ", ".join(f"{k} {v}" for k, v in top_[:12]))
    ppm = best_s[:, 0][best_s[:, 0] > 0]; ppm = ppm[torch.randperm(len(ppm), device=DEV)[:4_000_000]]
    log("best sample, pixels per metre (incl. photo weight): p10/p50/p90 " +
        "/".join(f"{float(v):.0f}" for v in ppm.quantile(torch.tensor([0.1, 0.5, 0.9], device=DEV))) +
        f"; texels finer than 1.5 cm in the best photo: {(ppm > 1 / 0.015).float().mean() * 100:.0f} %")
    for spec in (o.debug_box.split(";") if o.debug_box else []):
        lab, _, box = spec.rpartition(":")
        db = torch.tensor([float(v) for v in box.split(",")], device=DEV)
        inb = ((X >= db[[0, 2, 4]]) & (X <= db[[1, 3, 5]])).all(1) & (best_s[:, 0] > 0)
        ids = best_i[inb].long(); w = (best_s[inb] > 0).float()
        cnt = torch.zeros(len(cams), device=DEV).index_add_(0, ids.clamp(min=0).reshape(-1), w.reshape(-1))
        colsum = torch.zeros((len(cams), 3), device=DEV).index_add_(0, ids.clamp(min=0).reshape(-1), (best_c[inb].float() * w[..., None]).reshape(-1, 3))
        first = torch.zeros(len(cams), device=DEV).index_add_(0, ids[:, 0], torch.ones(len(ids), device=DEV))
        print(f"debug box {lab or box}: {int(inb.sum())} texels; photos (slots used, best-slot count, mean colour RGB, camera):")
        for j in cnt.argsort(descending=True)[:o.debug_n].tolist():
            if cnt[j] == 0:
                break
            m = colsum[j] / cnt[j]
            C = -cams[j]["R"].T @ cams[j]["t"]
            print(f"  {cams[j]['name'][:52]:52s} {int(cnt[j]):8d} {int(first[j]):8d}   {m[0]:3.0f} {m[1]:3.0f} {m[2]:3.0f}"
                  f"   cam [{C[0]:6.1f} {C[1]:6.1f} {C[2]:5.1f}]", flush=True)
    if o.debug_only:
        log("--debug-only: stopping after the photo report")
        return

    # ---------------------------------------------------------------- per-photo colour correction and blend
    # Photos are matched to each other: each photo's colour spread (20/50/80 % quantiles per channel) over the texels it
    # contributes to is mapped onto the current blended texture there; three rounds, then all corrections are rescaled
    # so the average correction is none (the texture keeps the photos' own average tone, not the network's).
    gains = torch.ones((len(cams), 3), device=DEV); offs = torch.zeros((len(cams), 3), device=DEV)
    sy = X[:, 1].half(); plate = (Xn[:, 1].abs() > 0.7) & (X[:, 1].abs() > 6.5) & (X[:, 2] > 7.5) & (X[:, 2] < 15.5)      # the hull's plating, for --even-sides
    del splat, Fv, X, Xn, bc, tcomp, tf
    torch.cuda.empty_cache()
    have = best_s[:, 0] > 0

    def blend():
        out = net.clone()
        for c0 in range(0, nt, 1 << 22):
            s_ = slice(c0, c0 + (1 << 22))
            ii = best_i[s_].long().clamp(min=0)
            cc = (best_c[s_].float() / 255) * gains[ii] + offs[ii]
            w = best_s[s_] ** o.wpow * (best_s[s_] > 0)
            for _ in range(2):                     # samples far from the others count less (people, cranes, pose errors)
                m = (cc * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1e-9)
                d = (cc - m[:, None]).norm(dim=-1)
                w = w * (1 / (1 + (d / 0.12) ** 2))
            m = (cc * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1e-9)
            h = have[s_]
            out[s_][h] = m[h]
        return out.clamp(0, 1)

    gen = torch.Generator(device=DEV).manual_seed(0)
    step = max(1, (nt * K) // 24_000_000)                              # every step-th texel, all its slots
    ts = torch.arange(0, nt, step, device=DEV)
    vi = (ts[:, None] * K + torch.arange(K, device=DEV)[None]).reshape(-1)
    vi = vi[best_s.reshape(-1)[vi] > 0]                                 # (texel, slot) pairs with a sample
    del ts
    pid = best_i.reshape(-1)[vi].int()
    oi = torch.argsort(pid); vi, pid = vi[oi], pid[oi]
    bounds = torch.searchsorted(pid, torch.arange(len(cams) + 1, device=DEV, dtype=torch.int32)).cpu().numpy()
    qs = torch.tensor([0.1, 0.5, 0.9], device=DEV)
    cnt = torch.zeros(len(cams), device=DEV)
    for rnd in range(3):
        target = blend()
        ng, no = gains.clone(), offs.clone()
        for j in range(len(cams)):
            sel = vi[bounds[j]:bounds[j + 1]]
            if len(sel) < 500:
                continue
            cnt[j] = len(sel)
            if len(sel) > 200_000:
                sel = sel[torch.randperm(len(sel), device=DEV, generator=gen)[:200_000]]
            x = best_c.reshape(-1, 3)[sel].float() / 255; y = target[sel // K]
            xl, yl = x.mean(1), y.mean(1)
            qxl, qyl = xl.quantile(qs), yl.quantile(qs)
            G = float(((qyl[2] - qyl[0]) / (qxl[2] - qxl[0]).clamp(min=0.05)).clamp(0.6, 1.6))       # contrast, all channels
            mx, my = x.median(0).values, y.median(0).values
            wb = ((my / my.mean().clamp(min=1e-3)) / (mx / mx.mean().clamp(min=1e-3)).clamp(min=1e-3)).clamp(0.87, 1.15)
            g_ = G * wb                                                                                    # bounded white balance
            ng[j] = g_; no[j] = (my - g_ * mx).clamp(-0.3, 0.3)
        wj = cnt / cnt.sum().clamp(min=1)                              # rescale: average correction = none
        G = (ng * wj[:, None]).sum(0); B = (no * wj[:, None]).sum(0)
        gains, offs = ng / G, (no - B) / G
        log(f"colour round {rnd + 1}: gains median {gains.median():.2f}, p10/p90 {gains.quantile(0.1):.2f}/{gains.quantile(0.9):.2f}")
    out = blend()
    if o.even_sides:                                                    # hardly any photo shows both sides: give their white paint the same neutral tone
        g = []
        for s_1 in (1, -1):
            k = torch.nonzero(plate & have & (sy * s_1 > 0))[:, 0]; k = k[torch.randperm(len(k), device=DEV, generator=gen)[:2_000_000]]; c = out[k]; l = c.mean(1)
            g.append(c[(l > l.quantile(0.5)) & (l < l.quantile(0.95))].median(0).values)
        want = max(float((g[0].mean() * g[1].mean()).sqrt()), 0.84); lg = [(want / q_.clamp(min=0.05)).clamp(0.7, 1.45).log() for q_ in g]; t_y = (sy.float() / 7.5).clamp(-1, 1)[:, None]
        for c0 in range(0, nt, 1 << 22):
            s_ = slice(c0, c0 + (1 << 22)); out[s_] = (out[s_] * (lg[0] * (1 + t_y[s_]) / 2 + lg[1] * (1 - t_y[s_]) / 2).exp()).clamp(0, 1)
        log("white paint port / starboard (RGB): " + " / ".join(" ".join(f"{255 * float(v):.0f}" for v in q_) for q_ in g) + f"; both brought to {255 * want:.0f}")
    out = (out * 255).round().to(torch.uint8)

    # ---------------------------------------------------------------- pages (fill outward so filtering shows no seams)
    files = []
    for p in range(npages):
        hp = used_h[p]
        page = np.zeros((hp, o.page, 3), np.uint8); msk = np.zeros((hp, o.page), np.uint8)
        sel = torch.nonzero(tp == p)[:, 0]
        xy = txy[sel].cpu().numpy(); page[xy[:, 1], xy[:, 0]] = out[sel].cpu().numpy(); msk[xy[:, 1], xy[:, 0]] = 1
        for _ in range(o.pad + 2):
            m3 = cv2.blur(msk.astype(np.float32), (3, 3))
            acc = cv2.blur(page.astype(np.float32) * msk[..., None], (3, 3))
            grow = (msk == 0) & (m3 > 0)
            page[grow] = (acc[grow] / m3[grow, None]).round().astype(np.uint8); msk[grow] = 1
        fn = run / "tex" / f"{prefix}_p{p}.jpg"
        cv2.imwrite(str(fn), page[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]); files.append(str(fn.resolve()))
        log(f"wrote {fn} ({o.page} x {hp})")

    # ---------------------------------------------------------------- Rhino binaries (straight mesh, mm), one per page
    Tm = json.load(open(o.tf))
    s_, R_, t_ = Tm["s"], np.array(Tm["R"]), np.array(Tm["t"])
    VN = vertex_normals(V2, F)
    for p in range(npages):
        fs = np.flatnonzero(fpage == p)
        Fp = Fd[fs]
        uvi, inv = np.unique(Fp, return_inverse=True)
        Fl = inv.reshape(-1, 3)
        xyz = ((s_ * V2[vsrc[uvi]] @ R_.T + t_) * 1000).astype(np.float32)
        uv = np.c_[UV[uvi, 0] / o.page, 1 - UV[uvi, 1] / used_h[p]].astype(np.float32)
        nrm = (VN[vsrc[uvi]] @ R_.T).astype(np.float32)
        fn = run / "rhino" / f"{prefix}_p{p}.bin"
        with open(fn, "wb") as f:
            f.write(np.array([len(xyz), len(Fl)], np.int32).tobytes())
            f.write(xyz.tobytes()); f.write(uv.tobytes()); f.write(nrm.tobytes()); f.write(Fl.astype(np.int32).tobytes())
        log(f"wrote {fn} ({len(xyz)} vertices, {len(Fl)} faces)")
    seen = (best_s[:, 0] > 0).float().mean().item()
    json.dump(dict(run=str(run), mesh=o.mesh, texel_m=o.texel, page=o.page, pages=files, used_height=used_h, charts=nch,
                   texels=nt, seen_fraction=round(seen, 4), photos=len(cams), k=K, minutes=round((time.time() - t0) / 60, 1),
                   misplaced_photos_left_out=hidden_out,
                   align=o.align, align_drop_px=o.align_drop_px, align_max_after=o.align_max_after, wpow=o.wpow, tex_exclude=o.tex_exclude,
                   box_masked={bx["label"]: bx["n"] for bx in ex_boxes},
                   per_photo_texels=sorted(stats, key=lambda r: -r[1])[:40],
                   gains={c["name"]: [round(float(v), 3) for v in gains[j]] + [round(float(v), 3) for v in offs[j]] for j, c in enumerate(cams)}),
              open(run / "tex" / f"{prefix}.json", "w"), indent=1)
    log(f"done in {(time.time() - t0) / 60:.1f} min; prefix {prefix}")


if __name__ == "__main__":
    main()
