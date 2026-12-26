"""Photos that look INTO an opening of the ship (from ahead, above, astern), with a wireframe of what we think is there.

The straight side views (ship_side_views.py) give an opening's outline; its floor, back wall and ends show in photos from the
front and from above (user 2026-12-25). This lists the photos whose camera looks at a box from a given direction and draws
named lines into them, so depth and ends can be read and checked.

usage (PYTHONPATH=.): python analysis/ship_into.py <out.jpg> --box x0,x1,y0,y1,z0,z1 [--dir x,y,z --cone 50] [--elev lo,hi]
    [--az lo,hi] [--lines file.json] [--top 12] [--skip 0] [--h 420] [--cols 3] [--photos a,b] [--per 1] [--pad .8] [--list] [--boxlines]
az = degrees from the bow (0 = camera dead ahead, 90 = port abeam, -90 = starboard abeam), elev = degrees above the horizon.
lines file: {"name": [[x,y,z],[x,y,z],...], ...} polylines in metres (frame of control-mesh-ba13)"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
from tools_fit_part import Fitter, scene
COL = [(0, 0, 255), (0, 220, 255), (255, 160, 0), (80, 255, 80), (255, 80, 255), (255, 255, 0), (120, 180, 255), (200, 200, 200)]


def looks(F, box, az=None, elev=None, dr=None, cone=50, names=None, per=1, top=12, skip=0, inside=.6, trust_all=None):
    lo, hi = np.array(box[::2], float), np.array(box[1::2], float); ctr = (lo + hi) / 2; P = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]); out = []
    for c in F.cams:
        v = c["C"] - ctr; d = np.linalg.norm(v); a = np.degrees(np.arctan2(v[1], v[0])); e = np.degrees(np.arcsin(v[2] / d)); n = c["name"].casefold()
        if names and not any(n.startswith(q.casefold()) for q in names): continue
        if not names:
            if az and not az[0] <= a <= az[1]: continue
            if elev and not elev[0] <= e <= elev[1]: continue
            if dr is not None and np.degrees(np.arccos(np.clip(v @ dr / d / np.linalg.norm(dr), -1, 1))) > cone: continue
        uv, z = F.proj(c, P); inn = (z > .5) & (uv[:, 0] > 0) & (uv[:, 0] < c["w"]) & (uv[:, 1] > 0) & (uv[:, 1] < c["h"])
        if inn.mean() < inside: continue
        out.append((c["fx"] / d, c, a, e, d))
    out.sort(key=lambda r: -r[0]); seen, sel = {}, []
    for r in out:
        k = scene(r[1]["name"])
        if seen.get(k, 0) >= per: continue
        seen[k] = seen.get(k, 0) + 1; sel.append(r)
    return sel[skip:skip + top]


def sheet(F, sel, box, lines, out, h=420, cols=3, pad=.8, boxlines=False, wide=1.8):
    lo, hi = np.array(box[::2], float), np.array(box[1::2], float); P = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]); tiles = []
    for px, c, a, e, d in sel:
        img = F.photo(c); uv, _ = F.proj(c, P); g = pad * px; x0, y0 = np.maximum(uv.min(0) - g, 0).astype(int); x1, y1 = np.minimum(uv.max(0) + g, [c["w"], c["h"]]).astype(int)
        if x1 - x0 < 8 or y1 - y0 < 8: continue
        s = min(h / (y1 - y0), wide * h / (x1 - x0)); cr = cv2.resize(img[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC); f = lambda q: tuple(int(v) for v in (q - [x0, y0]) * s * 8)
        for i, (nm, L) in enumerate(lines.items()):
            L = np.asarray(L, float); D = np.concatenate([L[k] + (L[k + 1] - L[k]) * np.linspace(0, 1, 12)[:, None] for k in range(len(L) - 1)]) if len(L) > 1 else L; q, z = F.proj(c, D); col = COL[i % len(COL)]
            for k in range(len(q) - 1):
                if z[k] > .5 and z[k + 1] > .5: cv2.line(cr, f(q[k]), f(q[k + 1]), col, 1, cv2.LINE_AA, 3)
            if len(L) == 1 and z[0] > .5: cv2.circle(cr, f(q[0]), 4 * 8, col, 1, cv2.LINE_AA, 3)
        if boxlines:
            for i in range(8):
                for b in range(3):
                    j = i ^ (1 << b)
                    if j > i: cv2.line(cr, f(uv[i]), f(uv[j]), (0, 255, 255), 1, cv2.LINE_AA, 3)
        t = f"{c['name'][:34]} {px:.0f}px/m az{a:.0f} el{e:.0f} {d:.0f}m"
        for w, k in ((3, (0, 0, 0)), (1, (0, 255, 0))): cv2.putText(cr, t, (4, 14), 0, .42, k, w)
        tiles.append(cr)
    if not tiles: print("no photos"); return
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]; rows = [np.hstack([cv2.copyMakeBorder(t, 0, max(q.shape[0] for q in r) - t.shape[0], 0, 5, cv2.BORDER_CONSTANT) for t in r]) for r in rows]; W = max(r.shape[1] for r in rows); cv2.imwrite(str(out), np.vstack([cv2.copyMakeBorder(r, 0, 5, 0, W - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--box", required=True); ap.add_argument("--dir"); ap.add_argument("--cone", type=float, default=50); ap.add_argument("--elev"); ap.add_argument("--az"); ap.add_argument("--lines"); ap.add_argument("--top", type=int, default=12); ap.add_argument("--skip", type=int, default=0); ap.add_argument("--h", type=int, default=420); ap.add_argument("--cols", type=int, default=3); ap.add_argument("--photos"); ap.add_argument("--per", type=int, default=1); ap.add_argument("--pad", type=float, default=.8); ap.add_argument("--list", action="store_true"); ap.add_argument("--boxlines", action="store_true"); ap.add_argument("--limit", type=float, default=.6); ap.add_argument("--inside", type=float, default=.6)
    o = ap.parse_args(); fl = lambda s: [float(v) for v in s.split(",")] if s else None; F = Fitter(limit=o.limit); sel = looks(F, fl(o.box), fl(o.az), fl(o.elev), None if not o.dir else np.array(fl(o.dir)), o.cone, o.photos.split(",") if o.photos else None, o.per, o.top, o.skip, o.inside)
    for px, c, a, e, d in sel: print(f"{px:5.0f} px/m  az {a:5.0f}  el {e:4.0f}  {d:5.0f} m  {c['name']}")
    if not o.list: sheet(F, sel, fl(o.box), json.load(open(o.lines, encoding="utf-8")) if o.lines else {}, o.out, o.h, o.cols, o.pad, o.boxlines)
