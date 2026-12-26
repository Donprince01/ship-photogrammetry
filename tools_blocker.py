"""Stop chosen photos from making mesh points inside 3D blocker zones; nothing behind a zone is blocked.

    python tools_blocker.py <work dir> <zones.json> [--mesh mesh.bin] [--dry] [--preview N]

Per photo the current mesh (<work>/rhino/mesh_high.bin by default, Rhino mm, from obj_to_bin.py) is
projected with a depth buffer, so every pixel knows the first surface it sees. Only pixels whose
first surface lies inside a zone are set to 0 (ignored) in that photo's mesher mask
(<work>/fusion-masks/<image>.png). A surface behind or in front of the zone stays usable.
Originals are kept once in <work>/fusion-masks-orig; every run starts from them.

Zones (Rhino metres, X bow, Y port, Z up), e.g. written by tools_blocker_rhino.py from Rhino:
{"zones": [{"name": "Rear deck blocker",
            "polygon": [[x, y], ...], "z": [zmin, zmax],        # or "box": [[x0,y0,z0],[x1,y1,z1]]
            "block_elevation_deg": [-90, 8],                    # photos seeing the zone centre at this angle
            "block_images": ["2wvUV9YMxco_*"],                  # optional, always block (fnmatch)
            "keep_images": ["pohjantahden_full_s497_*"]}]}      # optional, never block
Elevation angle = angle of the line photo -> zone centre above horizontal (negative = photo below it).
--preview N writes N before/after mask pictures to <work>/blocker-preview for checking.
Rerun the mesher on a fresh realityscan folder afterwards. Writes <work>/blocker-report.csv.
"""
import argparse, csv, fnmatch, json, shutil, sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from step4_anchored_ba import read_model
from ba_numpy import quat_to_R

GRID = 720          # depth buffer long side in pixels


def match(name, pats):
    return any(fnmatch.fnmatch(name.casefold(), p.casefold()) for p in pats or [])


def in_polygon(xy, poly):
    """Even-odd ray casting, vectorised over points."""
    x, y = xy[:, 0], xy[:, 1]; inside = np.zeros(len(xy), bool)
    px, py = poly[:, 0], poly[:, 1]; qx, qy = np.roll(px, -1), np.roll(py, -1)
    for ax, ay, bx, by in zip(px, py, qx, qy):
        hit = ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / np.where(by == ay, 1e-12, by - ay) + ax)
        inside ^= hit
    return inside


def zone_shape(z):
    if "box" in z:
        (x0, y0, z0), (x1, y1, z1) = z["box"]
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), z0, z1
    poly = np.array(z["polygon"], float)
    if np.allclose(poly[0], poly[-1]): poly = poly[:-1]
    return poly, z["z"][0], z["z"][1]


def load_mesh(path):
    a = open(path, "rb").read(); nv, nf = np.frombuffer(a, np.int32, 2)
    v = np.frombuffer(a, np.float32, 3 * nv, 8).reshape(-1, 3).astype(np.float64) / 1000
    f = np.frombuffer(a, np.int32, 3 * nf, 8 + 20 * nv).reshape(-1, 3)
    # vertices + face centres + edge midpoints: dense enough to splat without holes
    return np.r_[v, v[f].mean(1), (v[f[:, 0]] + v[f[:, 1]]) / 2, (v[f[:, 1]] + v[f[:, 2]]) / 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path); ap.add_argument("zones", type=Path)
    ap.add_argument("--mesh", type=Path); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--preview", type=int, default=0)
    o = ap.parse_args()
    work = o.work
    zones = json.loads(o.zones.read_text(encoding="utf-8"))["zones"]
    cams, images, _, _ = read_model(work / "dense" / "sparse")
    S = load_mesh(o.mesh or work / "rhino" / "mesh_high.bin")
    shapes = [zone_shape(z) for z in zones]
    inz = np.zeros(len(S), bool); zid = np.full(len(S), -1)
    for k, (poly, z0, z1) in enumerate(shapes):
        m = (S[:, 2] >= z0) & (S[:, 2] <= z1)
        m[m] = in_polygon(S[m, :2], poly)
        zid[m & ~inz] = k; inz |= m
    print(f"{len(S)} surface samples, {inz.sum()} inside zones", flush=True)
    masks, orig = work / "fusion-masks", work / "fusion-masks-orig"
    if not o.dry and not orig.exists():
        shutil.copytree(masks, orig)
    src = orig if orig.exists() else masks
    prev = work / "blocker-preview"
    if o.preview: prev.mkdir(exist_ok=True)
    rows, npv = [], 0
    for iid, (q, t, cid, name) in sorted(images.items(), key=lambda kv: kv[1][3]):
        R = quat_to_R(q); C = -R.T @ t
        mdl, w, h, p = cams[cid]
        if mdl != "PINHOLE": sys.exit(f"expected rectified PINHOLE cameras, got {mdl}")
        fx, fy, cx, cy = p
        sel = []
        for k, z in enumerate(zones):
            poly, z0, z1 = shapes[k]
            ctr = np.r_[poly.mean(0), (z0 + z1) / 2]; d = ctr - C
            elev = float(np.degrees(np.arcsin(-d[2] / np.linalg.norm(d))))
            a, b = z.get("block_elevation_deg", [None, None])
            why = ("" if match(name, z.get("keep_images")) else "listed" if match(name, z.get("block_images"))
                   else "elevation" if a is not None and a <= elev <= b else "")
            if why: sel.append((k, why, elev))
        if not sel:
            continue
        # depth buffer at reduced resolution: nearest surface sample per cell
        s = GRID / max(w, h); gw, gh = int(np.ceil(w * s)), int(np.ceil(h * s))
        # only the part of the picture where a selected zone can appear matters
        corners = np.array([[x, y, zz] for k, _, _ in sel for (x, y) in shapes[k][0] for zz in shapes[k][1:]])
        Pc = corners @ R.T + t
        if (Pc[:, 2] <= 0.5).any():
            u0, v0, u1, v1 = 0, 0, gw, gh
        else:
            uc = (fx * Pc[:, 0] / Pc[:, 2] + cx) * s; vc = (fy * Pc[:, 1] / Pc[:, 2] + cy) * s
            u0, v0 = max(0, uc.min() - 3), max(0, vc.min() - 3); u1, v1 = min(gw, uc.max() + 3), min(gh, vc.max() + 3)
            if u0 >= u1 or v0 >= v1:
                for k, why, elev in sel: rows.append((name, zones[k]["name"], round(elev, 1), why, "zone outside picture", 0))
                continue
        P = S @ R.T + t; ok = P[:, 2] > 0.5
        u = (fx * P[ok, 0] / P[ok, 2] + cx) * s; v = (fy * P[ok, 1] / P[ok, 2] + cy) * s
        idx = np.flatnonzero(ok)
        keep = (u >= u0) & (u < u1) & (v >= v0) & (v < v1)
        u, v, idx = u[keep].astype(int), v[keep].astype(int), idx[keep]
        cell = v * gw + u; depth = P[idx, 2]
        order = np.lexsort((depth, cell))                  # per cell, nearest first
        cell, idx = cell[order], idx[order]
        first = np.r_[True, cell[1:] != cell[:-1]]
        near = np.full(gw * gh, -1); near[cell[first]] = idx[first]
        occ = near >= 0
        full = np.zeros((h, w), np.uint8); removed = {}
        for k, why, elev in sel:
            hit = np.zeros(gw * gh, bool); hit[occ] = zid[near[occ]] == k
            hit = hit.reshape(gh, gw).astype(np.uint8)
            # close small gaps between samples, but never take cells whose first surface is outside
            outside = occ.reshape(gh, gw) & (hit == 0)
            grow = hit
            for _ in range(2):
                grow = cv2.dilate(grow, np.ones((3, 3), np.uint8)); grow[outside] = 0
            up = cv2.resize(grow, (w, h), interpolation=cv2.INTER_NEAREST)
            removed[k] = up; full |= up
        if not full.any():
            for k, why, elev in sel: rows.append((name, zones[k]["name"], round(elev, 1), why, "nothing of zone visible", 0))
            continue
        mask = cv2.imread(str(src / (name + ".png")), cv2.IMREAD_GRAYSCALE)
        new = mask.copy(); new[full > 0] = 0
        for k, why, elev in sel:
            rows.append((name, zones[k]["name"], round(elev, 1), why, "blocked", int(((mask > 0) & (removed[k] > 0)).sum())))
        if o.preview and npv < o.preview and int(((mask > 0) & (full > 0)).sum()) > 500:
            img = cv2.imread(str(work / "dense" / "images" / name))
            if img is not None:
                vis = img.copy(); vis[(mask > 0) & (full > 0)] = (0, 0, 255)
                sc = 900 / max(w, h)
                cv2.imwrite(str(prev / (name + ".jpg")), cv2.resize(np.hstack([img, vis]), None, fx=sc, fy=sc))
                npv += 1
        if not o.dry:
            out = masks / (name + ".png"); out.unlink()   # never write through a hard link
            cv2.imwrite(str(out), new)
    with open(work / "blocker-report.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["image", "zone", "elevation_deg", "why", "action", "ship_pixels_removed"]); wr.writerows(rows)
    b = [r for r in rows if r[4] == "blocked"]
    print(f"{len({r[0] for r in b})} photos blocked in at least one zone, {sum(r[5] for r in b)} ship pixels removed"
          + (" (dry run, masks unchanged)" if o.dry else ""), "->", work / "blocker-report.csv")


if __name__ == "__main__":
    main()
