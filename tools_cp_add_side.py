"""Reference two side-hull points (a port/starboard pair at the same station) in every frame where it is safe.

    python tools_cp_add_side.py <run-tag> <project.rsproj> <in.csv> <out.csv> "<spec>" [max_angle=60] [drop_err=no]

  spec: "5/0 0/5" (side points: normal from the partner across the beam) and/or "deck:2,23,44" (flat deck)

  - cameras: gcp_curate3/<run-tag>_out/cams; the points are triangulated from their clicks (inliers < 4 px)
  - hull side normal of each point = direction from the other point of the pair (they sit across the beam)
  - a view is only used when its viewing direction is within max_angle of that normal (no grazing views)
  - aligned frames: projected position refined by NCC against the closest well-fitting click, warped into
    the target view through the side plane (NCC > 0.8, clear peak, < 6 px from the projection), then a
    re-triangulation check (< 4 px)
  - unaligned video frames: tracked from good clicks of the same shot (forward-backward check), but only
    when the nearest aligned frame of that shot (within 15 frames) passes the angle test
  - video clicks of the pair that are > 10 px off are removed (single photos are kept)
Writes out.csv, out.csv.log and check sheets <run-tag>_out/side/<point>_new.jpg
"""
import collections
import re
import sys
from pathlib import Path

import cv2
import numpy as np

import tools_cp_crossref as X_
import tools_cp_propagate as P_
import tools_cp_refine as R_
import tools_save_analyse as T
from tools_gcp_from_hull import read_cam


_BLUE = {}


def blueness(I):
    """How blue each pixel is (the hull's blue band), lightly smoothed; cached per image."""
    key = (id(I), I.shape, int(I[::97, ::97].sum()))
    if key not in _BLUE:
        f = I.astype(np.float32)
        b = f[..., 0] - 0.5 * f[..., 1] - 0.5 * f[..., 2]
        _BLUE[key] = cv2.GaussianBlur(b, (0, 0), 1.0)
        if len(_BLUE) > 60:
            _BLUE.pop(next(iter(_BLUE)))
    return _BLUE[key]


def main(tag, proj_file, inp, outp, spec, max_angle=60, drop_err="no"):
    """spec: space separated "a/b" (side point a, normal from point b towards a) and
    "deck:a,b,c,..." (points on one flat deck; normal = fitted plane, facing the cameras)."""
    max_angle = float(max_angle)
    out = T.G / f"{tag}_out"
    (out / "side").mkdir(exist_ok=True)
    t = Path(proj_file).read_text(encoding="utf-8")
    base = Path(proj_file).parent
    files = [(base / f.replace("\\", "/")).resolve() for f in re.findall(r'<input [^>]*?fileName="([^"]*)"', t)]
    names = collections.Counter(f.name for f in files)
    usable = {f.as_posix().lower(): f for f in files if names[f.name] == 1 or "/input/" in f.as_posix()}
    cams = {}
    for x in (out / "cams").rglob("*.xmp"):
        c = read_cam(x)
        k = (X_.W / x.relative_to(out / "cams")).with_suffix(".jpg").as_posix().lower()
        if c and c["f"] * 36 < 150 and k in usable:
            cams[k] = c
    size = {}

    def wh(k):
        if k not in size:
            I = X_.Img.get(usable[k])[0]
            size[k] = (I.shape[1], I.shape[0])
        return size[k]

    rows = []
    for l in Path(inp).read_text(encoding="utf-8").splitlines():
        p = [q.strip() for q in l.split(",")]
        if len(p) >= 4:
            rows.append([p[0], p[1], float(p[2]), float(p[3])])
    pairs, decks = [], []
    for s in spec.split():
        if s.startswith("deck:"):
            decks.append([f"point {x}" for x in s[5:].split(",")])
        else:
            a, b = s.split("/")
            pairs.append((f"point {a}", f"point {b}"))
    pts = list(dict.fromkeys([a for a, _ in pairs] + [x for d in decks for x in d]))
    need = list(dict.fromkeys(pts + [b for _, b in pairs]))
    clicks = collections.defaultdict(dict)
    for path, pt, u, v in rows:
        clicks[pt][Path(path).resolve().as_posix().lower()] = (u, v)

    Xs, good, errs = {}, {}, {}
    for pt in need:
        obs = [(k, u, v, cams[k], *wh(k), T.Pmat(cams[k], *wh(k))) for k, (u, v) in clicks[pt].items() if k in cams]
        if len(obs) < 3:
            print(pt, "has only", len(obs), "aligned clicks: skipped", flush=True)
            continue
        X, e = T.robust(obs, tol=4.0)
        sc = np.array([1920 / max(o[4], o[5]) for o in obs])
        inl = [o for o, ee, s in zip(obs, e, sc) if ee * s < 4]
        Xs[pt] = T.triangulate(inl)
        good[pt] = inl
        errs[pt] = {o[0]: ee * s for o, ee, s in zip(obs, e, sc)}
        print(pt, len(obs), "aligned clicks,", len(inl), "within 4 px", flush=True)
    normal = {}
    for a, b in pairs:
        if a in Xs and b in Xs:
            normal[a] = (Xs[a] - Xs[b]) / np.linalg.norm(Xs[a] - Xs[b])
            print(a, "side normal from", b, "- distance", round(float(np.linalg.norm(Xs[a] - Xs[b])), 2), flush=True)
    for d in decks:
        P = np.array([Xs[x] for x in d if x in Xs])
        c0 = P.mean(0)
        _, sv, Vt = np.linalg.svd(P - c0)
        nd = Vt[2]
        look = np.mean([(o[3]["C"] - Xs[x]) / np.linalg.norm(o[3]["C"] - Xs[x]) for x in d if x in good for o in good[x]], 0)
        if nd @ look < 0:
            nd = -nd
        print("deck", d, "flatness (rms off plane):", round(float(np.sqrt(np.mean(((P - c0) @ nd) ** 2))), 3), flush=True)
        for x in d:
            if x in Xs:
                normal[x] = nd
            else:
                # clicked in only 1-2 aligned pictures: the click's ray meets the deck plane
                obs = [(k, u, v, cams[k], *wh(k), T.Pmat(cams[k], *wh(k))) for k, (u, v) in clicks[x].items() if k in cams]
                if not obs:
                    print(x, "has no aligned click: skipped", flush=True)
                    continue
                hits = []
                for o in obs:
                    Kc = X_.K_of(o[3], o[4], o[5])
                    dr = o[3]["R"].T @ (np.linalg.inv(Kc) @ np.array([o[1], o[2], 1.0]))
                    hits.append(o[3]["C"] + dr * ((nd @ (c0 - o[3]["C"])) / (nd @ dr)))
                Xs[x], good[x], normal[x] = np.mean(hits, 0), obs, nd
                print(x, "placed on the deck plane from", len(obs), "click(s):", np.round(Xs[x], 2), flush=True)
    pts = [p_ for p_ in pts if p_ in normal]

    def angle(pt, c):
        d = (c["C"] - Xs[pt]) / np.linalg.norm(c["C"] - Xs[pt])
        return float(np.degrees(np.arccos(np.clip(d @ normal[pt], -1, 1))))

    log, stats = [], collections.Counter()
    # 1. drop bad video clicks
    removed = set()
    for pt in (pts if drop_err != "none" else []):
        for k, e in errs.get(pt, {}).items():
            if drop_err == "yes" and e > 10 and re.search(r"_\d{4}$", Path(k).stem):
                removed.add((k, pt))
                log.append(f"{pt}: removed {Path(k).name} ({e:.0f} px off)")
        for k in clicks[pt]:
            if k in cams and angle(pt, cams[k]) > max_angle + 10 and re.search(r"_\d{4}$", Path(k).stem):
                removed.add((k, pt))
                log.append(f"{pt}: removed {Path(k).name} (grazing view {angle(pt, cams[k]):.0f} deg)")
    rows = [r for r in rows if (Path(r[0]).resolve().as_posix().lower(), r[1]) not in removed]
    stats["removed"] = len(removed)

    new = []        # (pt, key, u, v, how)
    # 2. aligned frames
    for pt in pts:
        X = Xs[pt]
        n = normal[pt]
        dirs = {o[0]: (o[3]["C"] - X) / np.linalg.norm(o[3]["C"] - X) for o in good[pt]}
        cand = []
        for k, ct in cams.items():
            if k in clicks[pt]:
                continue
            a = angle(pt, ct)
            if a > max_angle:
                stats[pt + " too oblique"] += 1
                continue
            w, h = wh(k)
            Kt = X_.K_of(ct, w, h)
            (u0, v0), z = X_.proj(ct, Kt, X)
            s = max(w, h) / 1920
            r, R = int(round(X_.RP * s)), int(round(X_.RS * s))
            if z <= 0 or not (r + R + 2 < u0 < w - r - R - 2 and r + R + 2 < v0 < h - r - R - 2):
                continue
            dt = (ct["C"] - X) / np.linalg.norm(ct["C"] - X)
            refs = sorted(dirs, key=lambda kk: -(dt @ dirs[kk]))[:3]
            It, gt = X_.Img.get(usable[k])
            bt = blueness(It)
            found = []
            for kr in refs:
                o = next(o for o in good[pt] if o[0] == kr)
                cr, Kr = o[3], X_.K_of(o[3], o[4], o[5])
                # the reference click's ray hits the side plane at Xr; that 3D spot is what we look for
                ur, vr = clicks[pt][kr]
                d = cr["R"].T @ (np.linalg.inv(Kr) @ np.array([ur, vr, 1.0]))
                Xr = cr["C"] + d * ((n @ (X - cr["C"])) / (n @ d))
                (u1, v1), _ = X_.proj(ct, Kt, Xr)
                ui, vi = int(round(u1)), int(round(v1))
                if not (r + R + 2 < ui < w - r - R - 2 and r + R + 2 < vi < h - r - R - 2):
                    continue
                Ir, gref = X_.Img.get(usable[kr])
                score = 0
                for ref_map, tgt_map in ((gref, gt), (blueness(Ir), bt)):
                    patch = X_.warp_ref(ref_map, cr, Kr, ct, Kt, Xr, n, ui, vi, r)
                    if np.isnan(patch).any() or patch.std() < 2:
                        score = None
                        break
                    area = tgt_map[vi - r - R:vi + r + R + 1, ui - r - R:ui + r + R + 1]
                    score = score + cv2.matchTemplate(area, patch.astype(np.float32), cv2.TM_CCOEFF_NORMED) / 2
                if score is None:
                    continue
                _, best, _, (px, py) = cv2.minMaxLoc(score)
                if best < 0.75:
                    continue
                s2 = score.copy()
                s2[max(0, py - 4):py + 5, max(0, px - 4):px + 5] = -1
                found.append((ui - R + px, vi - R + py, best, kr, float(s2.max())))
            if len(refs) == 1 and len(found) == 1 and found[0][2] >= 0.85 and found[0][4] < found[0][2] - 0.08:
                found = found * 2          # single reference: accepted only with a strong, unique peak
            if len(found) < 2:
                stats[pt + " no clear match"] += 1
                continue
            F = np.array([f[:2] for f in found])
            med = np.median(F, 0)
            agree = [f for f in found if np.hypot(*(np.array(f[:2]) - med)) / s < 2.0]
            if len(agree) < 2:
                stats[pt + " refs disagree"] += 1
                continue
            mu, mv = np.mean([f[:2] for f in agree], 0)
            best = float(np.mean([f[2] for f in agree]))
            kr = agree[0][3]
            if np.hypot(mu - u0, mv - v0) / s > 25:
                stats[pt + " far from projection"] += 1
                continue
            cand.append((k, float(mu), float(mv), ct, w, h, kr, best))
        allo = good[pt] + [(k, mu, mv, ct, w, h, T.Pmat(ct, w, h)) for k, mu, mv, ct, w, h, _, _ in cand]
        X2 = T.triangulate(allo)
        for k, mu, mv, ct, w, h, kr, best in cand:
            (pu, pv), _ = X_.proj(ct, X_.K_of(ct, w, h), X2)
            if np.hypot(pu - mu, pv - mv) * 1920 / max(w, h) < 10:
                new.append((pt, k, mu, mv, f"aligned, ncc {best:.2f}, ref {Path(kr).name}"))
            else:
                stats["inconsistent"] += 1

    # 3. unaligned video frames: track along the shot from good + new clicks (chained)
    frames = collections.defaultdict(dict)
    for k, f in usable.items():
        m = re.match(r"(.+)_(\d{4})$", f.stem)
        if m:
            frames[m.group(1)][int(m.group(2))] = k
    cache = {}
    for pt in pts:
        have = {o[0]: (o[1], o[2]) for o in good[pt]}
        have.update({k: uv for k, uv in clicks[pt].items() if k not in cams and k in usable and (k, pt) not in removed})
        have.update({k: (u, v) for p2, k, u, v, _ in new if p2 == pt})
        clicked = set(clicks[pt]) | set(have)
        ok_shot = {}
        for shot, fr in frames.items():
            al = {i: k for i, k in fr.items() if k in cams}
            for i, k in fr.items():
                near = sorted(al, key=lambda j: abs(j - i))
                ok_shot[k] = bool(near) and abs(near[0] - i) <= 15 and angle(pt, cams[al[near[0]]]) <= max_angle
        for _ in range(15):
            props = collections.defaultdict(list)
            for k, (u, v) in list(have.items()):
                m = re.match(r"(.+)_(\d{4})$", usable[k].stem)
                if not m:
                    continue
                for j, tk in frames[m.group(1)].items():
                    if abs(j - int(m.group(2))) > 3 or tk in clicked:
                        continue
                    if tk in cams:
                        if angle(pt, cams[tk]) > max_angle:
                            continue
                    elif not ok_shot.get(tk):
                        continue
                    sp, tp = usable[k], usable[tk]
                    sh = P_.shift(sp, tp, cache)
                    if sh is None:
                        continue
                    src, dst = R_.prep(sp, cache), R_.prep(tp, cache)
                    fw = P_.track(src, u, v, dst, u + sh[0], v + sh[1])
                    if fw is None:
                        continue
                    bw = P_.track(dst, fw[0], fw[1], src, u, v)
                    if bw is None or np.hypot(bw[0] - u, bw[1] - v) > 1.5 / src[1]:
                        continue
                    nc = P_.ncc_at(src, u, v, dst, fw[0], fw[1])
                    if nc > 0.85:
                        props[tk].append((fw[0], fw[1], nc, sp.name))
            added = 0
            for tk, P in props.items():
                A = np.array([[p[0], p[1]] for p in P])
                med = np.median(A, 0)
                agree = [p for p in P if np.hypot(*(np.array(p[:2]) - med)) < 2.0]
                if len(agree) >= 2 or (len(P) == 1 and P[0][2] > 0.9):
                    uv = np.median(np.array([p[:2] for p in agree]), 0)
                    if tk in cams:
                        w, h = wh(tk)
                        (pu, pv), _ = X_.proj(cams[tk], X_.K_of(cams[tk], w, h), Xs[pt])
                        if np.hypot(pu - uv[0], pv - uv[1]) * 1920 / max(w, h) > 25:
                            stats["tracked but off the projection"] += 1
                            continue
                    have[tk] = (float(uv[0]), float(uv[1]))
                    clicked.add(tk)
                    new.append((pt, tk, float(uv[0]), float(uv[1]), "tracked from " + ", ".join(p[3] for p in agree)))
                    added += 1
            if not added:
                break

    for pt, k, u, v, how in new:
        rows.append([str(usable[k]).replace("/", "\\"), pt, u, v])
        log.append(f"{pt}: + {usable[k].name} ({how})")
    cnt = collections.Counter((pt, "aligned" if how.startswith("aligned") else "tracked") for pt, _, _, _, how in new)
    print("added:", dict(cnt), "|", dict(stats), flush=True)
    with open(outp, "w", encoding="utf-8") as f:
        for path, pt, u, v in rows:
            f.write(f"{path}, {pt}, {u:.2f}, {v:.2f}\n")
    Path(str(outp) + ".log").write_text("\n".join(log) + "\n", encoding="utf-8")
    # check sheets of the new clicks
    for pt in pts:
        tiles = []
        for p2, k, u, v, how in new:
            if p2 != pt:
                continue
            I = X_.Img.get(usable[k])[0]
            s = 1920 / I.shape[1]
            J = cv2.copyMakeBorder(cv2.resize(I, None, fx=s, fy=s), 80, 80, 80, 80, cv2.BORDER_CONSTANT)
            c = J[int(v * s):int(v * s) + 160, int(u * s):int(u * s) + 160].copy()
            cv2.drawMarker(c, (80, 80), (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
            cv2.putText(c, usable[k].stem[-22:], (2, 150), 0, 0.33, (0, 255, 255), 1)
            cv2.putText(c, how[:7], (2, 12), 0, 0.35, (0, 255, 255), 1)
            tiles.append(c)
        if tiles:
            while len(tiles) % 10:
                tiles.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(out / "side" / f"{pt.replace(' ', '_')}_new.jpg"),
                        np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)]))


if __name__ == "__main__":
    main(*sys.argv[1:])
