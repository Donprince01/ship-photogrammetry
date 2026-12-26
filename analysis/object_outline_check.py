"""Outline check of object meshes: the mesh is drawn into every photo (behind whatever of the ship stands in front of it) and
its outline compared with the object's mask. Same photos, masks and pixels for every mesh, so versions can be compared.

usage (PYTHONPATH=.): python analysis/object_outline_check.py <object> <out prefix|-> label=mesh.obj [...]
        [--align align4.json] [--masks masks_parts4] [--drop drop_v3.txt] [--sheet 12]
writes <out>_<label>.jpg: the sharpest photos, mask outline red, mesh outline green"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools_object_masks as M  # noqa: E402
import tools_shipsdf_object as S  # noqa: E402
from tools_sil_eval import read_obj  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("object"); ap.add_argument("out"); ap.add_argument("meshes", nargs="+"); ap.add_argument("--align", default="align4.json"); ap.add_argument("--masks", default="masks_parts4"); ap.add_argument("--drop", default="drop_v3.txt")
ap.add_argument("--sheet", type=int, default=12); ap.add_argument("--run", default="work-rs-data2/shipsdf/run31"); ap.add_argument("--mesh", default="sdf_recess7_obj"); ap.add_argument("--pick", default="", help="photos for the sheet (names, comma)"); ap.add_argument("--tile", type=int, default=620); o = ap.parse_args()
torch.cuda.set_per_process_memory_fraction(0.35); d = Path("work-rs-data2/objects") / o.object
a = argparse.Namespace(name=o.object, run=o.run, align=str(d / o.align), mesh=o.mesh, drop=str(d / o.drop) if o.drop else "", max_px=900, tol=0.12, min_pxm=0.0, tol_obj=0.15, masks=o.masks)
_, ob, ph = S.setup(a); cams = {c["name"]: c for c in M.cameras(Path(o.run), align=a.align)[0]}
pick = [k for k, m in enumerate(ph.meta) if any(m["name"].startswith(p) for p in o.pick.split(",") if p)] or sorted(range(len(ph.meta)), key=lambda k: -ph.meta[k]["pxm"])[:o.sheet]
for t in o.meshes:
    lab, f = t.split("=", 1); V, F = read_obj(f, yup=False); V = np.asarray(V, float); T = V[F]; A = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
    n = np.maximum(1, np.ceil(A / 0.012 ** 2 * 1.6)).astype(int); i = np.repeat(np.arange(len(F)), n); r = np.random.default_rng(0).random((len(i), 2)); s = r.sum(1) > 1; r[s] = 1 - r[s]; P = T[i, 0] + r[:, :1] * (T[i, 1] - T[i, 0]) + r[:, 1:] * (T[i, 2] - T[i, 0]); P = torch.as_tensor(P, dtype=torch.float32, device=S.DEV); rows, tiles = [], {}
    for k, m in enumerate(ph.meta):
        c = cams[m["name"]]; W, H, off = m["Wc"], m["Hc"], m["off"]; u, v, z, dist = M.project(torch.as_tensor(M.box_corners(np.array(ob["box"])), dtype=torch.float32, device=S.DEV), c)
        x0, y0, x1, y1 = int(max(0, np.floor(float(u.min())) - 4)), int(max(0, np.floor(float(v.min())) - 4)), int(min(c["w"], np.ceil(float(u.max())) + 4)), int(min(c["h"], np.ceil(float(v.max())) + 4)); q = 2 if W * H < 250000 else 1
        zb = M.depth_map(P, c, (x0, y0, x1, y1), q * W / (x1 - x0)); zb = torch.nn.functional.interpolate(zb[None, None], (H, W), mode="nearest")[0, 0].reshape(-1); j = torch.arange(off, off + W * H, device=S.DEV); mm, tm = ph.mask[j], ph.term[j]; obj = mm >= 128; known = obj | (mm < 50)
        pred = known & (zb < tm + torch.where(obj, ph.tol + 0.15, 0.0)); inter, uni = int((pred & obj).sum()), int((pred | obj).sum()); rows.append((inter / max(1, uni), int((pred & ~obj).sum()), int((obj & ~pred).sum()), int(obj.sum()), m["name"], m["pxm"]))
        if k in pick:
            im = ph.rgb[j].view(H, W, 3).cpu().numpy()[:, :, ::-1].copy(); g = o.tile / max(W, H); im = cv2.resize(im, None, fx=g, fy=g, interpolation=cv2.INTER_CUBIC)
            for q_, col in ((obj, (0, 0, 255)), (pred, (0, 230, 0))):
                b = cv2.resize(q_.view(H, W).cpu().numpy().astype(np.uint8) * 255, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR); ct, _ = cv2.findContours((b > 127).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, ct, -1, col, 1)
            cv2.putText(im, f"{m['name'][:44]} {rows[-1][0]:.2f} {m['pxm']:.0f}px/m", (3, 12), 0, .42, (0, 255, 255), 1, cv2.LINE_AA); tiles[k] = im
    v = np.array([r_[0] for r_ in rows]); ex, mi, tot = (sum(r_[a_] for r_ in rows) for a_ in (1, 2, 3)); print(f"{lab:12s} overlap median {np.median(v):.3f}, worst tenth below {np.quantile(v, .1):.3f}; too much {100 * ex / tot:.1f} %, missing {100 * mi / tot:.1f} % of the outline's area; worst: " + ", ".join(f"{r_[4][:26]} {r_[0]:.2f}" for r_ in sorted(rows)[:5]), flush=True)
    if o.out != "-":
        L = [tiles[k] for k in pick if k in tiles]; hh = max(t_.shape[0] for t_ in L); L = [np.pad(t_, ((0, hh - t_.shape[0] + 4), (0, o.tile - t_.shape[1] + 4), (0, 0))) for t_ in L]; cols = 3
        while len(L) % cols: L.append(np.zeros_like(L[0]))
        cv2.imwrite(f"{o.out}_{lab}.jpg", np.vstack([np.hstack(L[i_:i_ + cols]) for i_ in range(0, len(L), cols)]), [1, 90])
