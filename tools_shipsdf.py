"""Ship SDF: our own surface reconstruction from the BA cameras, the photos and the SAM ship masks (PyTorch, GPU).

    python tools_shipsdf.py train <ba-dir> <out-dir> [--iters 20000] [--holdout 20] [--points] [--zmin 4.6] ...
    python tools_shipsdf.py mesh  <ba-dir> <out-dir> [--step 0.1]

A neural signed distance field rendered with NeuS volume rendering, fitted to every photo at once:
  * colour loss inside the ship masks, with a per-photo appearance code (light, exposure, white balance);
  * mask loss: the rendered outline must match the SAM mask (photos taken from outside the ship only);
  * carving: points that at least 20 % (and 3) of the trusted photos seeing them put outside the mask must be outside
    the ship, checked for random points and for every point that carries weight on the rendered rays; --trust drops
    photos whose mask disagrees with the hull (wrong pose / wrong object) and takes the outline vote from photos where
    the ship is partly hidden (cranes, piers, shore);
  * mirror symmetry about the centreline (BA frame Y = 0): the fine geometry is a function of (x, |y|, z);
    a coarse (~0.4 m) non-symmetric correction, kept small by a penalty, lets real asymmetric parts appear;
  * BA tie points pulled onto the surface with a robust (Cauchy) loss, weighted by how well each is triangulated
    (optionally the control points too, --points); the line of sight from each photo to each tie point it sees must be
    empty (free space), except for photos taken from inside the model and lines to ties deep inside it (wrong matches);
  * eikonal term, normal smoothness (5 cm) and coarse-to-fine hash levels keep the surface smooth;
  * below the lowest open deck (--solid-below) the hull is solid: a point with hull wall further out to its side is inside;
  * --flat ids: a flat clear deck (helideck) lies on the plane of its control points, with free space above it;
  * --bend: the mirror plane may bend sideways (quadratic along the ship) where the camera solution is bent; control points
    and flat decks move with it, and the mesh is also written straight (bend taken out) for Rhino;
  * --ema-start: the saved model is the average of the weights over the last part of the run;
  * --tie-floor/--tie-gain/--tie-fade: tie weights from their measured precision, fading in the second half;
  * --ties-npz: surface points made from the ship-wide camera solve's details (tools_tie_planes.py): averaged over the flat patch
    around them, each with its own error; they replace the BA's raw ties in the surface term (2026-12-25);
  * --pose: a small learned rotation per photo (bounded by --pose-max) absorbs camera pose errors;
  * --w-fair: fairness batten along the ship, robust third difference of the SDF over 3 m (flattens swells, keeps edges);
    --fair-axes xyz also runs it up the walls and across fore/aft faces and decks;
  * newly switched-on parts (asymmetric correction, camera corrections) get their learning rate ramped in (--ramp).
  * --w-vis: line of sight. Air that no training photo can see past the model's own surfaces must be solid (no inner
    cavities, tunnels or walls where no photo looks); --free-solid drops free-space lines that cross more than that
    much of the model (mismatched ties, wrong camera poses); --drop-tie-scenes leaves out ties seen only by one
    video scene whose camera path is wrong.
  * --prior grid.npz: a solid that the shape always contains (union, min of the two distances), e.g. the inside of the
    user's own model a little shrunk (work-rs-data2/usermodel/um_prior.py); photos can add to it but not dig into it.
    Cameras outside the prior stand in open air: their lines of sight count even where the model is still solid there,
    are never dropped by --free-solid, and --w-camair keeps the air around them (--camair-r m) empty.
    The grid file may also hold 'air': a layer above open decks that must stay empty (--w-deckair), and that the mesh
    step never fills as unseen or enclosed air.
    --w-track: near the prior's surface the network itself must be at least as solid as the prior. Without it the
    union hides the network wherever the prior is the surface (no gradient), and a prior deck that is too low stays.
  * --points-extra/--w-cpx: automatic control points (tools_auto_points.py) on the surface; --cpx-patch r: a disc of
    radius r around each of them, in the surface plane, too (a wall that is off moves as a whole, not by a bump);
    --cpx-patch-cos c keeps only disc samples on the point's own face (normal within acos c), for larger discs.
    --cpx-patch-outer R adds a ring from r to R with its own sample count, weight and face gate, plus a tighter
    off-surface limit (--cpx-patch-outer-maxoff), so a flat wall follows its points further out than r.
  * --sides zones: port and starboard each have their own fine detail there (the lifeboat bay, the notch, the cranes and the
    recesses differ per side; with mirrored detail one side's wall closed the other side's opening). --init/--start-at/
    --lr-scale: go on from an earlier run (run 33 = run 32 + own sides + the air on the lines of sight to checked points,
    given as the air grid of --prior; user 2026-12-25: the recesses must get their shape from points, not from cuts).
  * --cam-override json: camera poses that replace the BA's (work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json:
    two aft-deck photos the BA solved as 75-80 mm telephoto from ~30 m forward, above the bridge; re-solved at their real
    40/50 mm-eq, standing on the deck behind the compass deck; 2026-12-20).
    Its tex_exclude polygons (foreground the model lacks: near railings, tarps, mast stays, people) give no training rays.
    Stored in model.pt, so "mesh" uses the same poses.
The volume is cut at the waterline (--zmin): nothing below it is visible in the photos.
Out-dir gets model.pt, train.log, and from "mesh": sdf_mesh.obj (BA frame, metres, Z up) + sdf_mesh_colors.npy;
loose pieces smaller than 2 % of the ship (floaters) are dropped unless --keep-loose; air that none of the run's photos
can see (line of sight, unless --no-vis-fill) and enclosed empty space are filled (no inner walls).
"""
import argparse
import contextlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from tools_sil_eval import read_cameras

DEV = "cuda"
CENTER = torch.tensor([52.0, 0.0, 22.0])
CENTER_F = tuple(float(v) for v in CENTER)
SCALE = 56.0
OFF8 = torch.tensor([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)])


# ----------------------------------------------------------------------------------------------- data
LEAN = False          # --lean


class Runs:
    """A long list of pixel numbers (rising within each photo) kept as its runs of neighbours: 1 million runs instead of 175 million numbers.
    runs[p]: the numbers at places p of the list; runs.find(g): the places of the numbers g in a list that rises throughout (-1: not in it)."""

    def __init__(self, a):
        at = torch.nonzero(torch.cat([torch.ones(1, dtype=torch.bool), a[1:] != a[:-1] + 1])).squeeze(1)
        self.first, self.cum = a[at].long().to(DEV), at.to(DEV); self.count = torch.diff(torch.cat([at, torch.tensor([len(a)])])).to(DEV)

    def __getitem__(self, p):
        j = torch.searchsorted(self.cum, p, right=True) - 1
        return self.first[j] + p - self.cum[j]

    def find(self, g):
        j = (torch.searchsorted(self.first, g, right=True) - 1).clamp(min=0); d = g - self.first[j]
        return torch.where((d >= 0) & (d < self.count[j]), self.cum[j] + d, -torch.ones_like(d))


class Colours:
    """The photos' colours only on the ship and in the band around its outline (nothing else is ever compared): colours[g] as if all were there, black elsewhere"""

    def __init__(self, pix, mask, off, lists):
        keep = mask >= 100
        for l in lists:
            for o_, a in zip(off, l):
                keep[a.long() + o_] = True
        a = torch.nonzero(keep).squeeze(1); self.shape = pix.shape; self.at = Runs(a); self.val = torch.cat([pix[a], torch.zeros(1, 3, dtype=pix.dtype)]).to(DEV)

    def __getitem__(self, g):
        return self.val[self.at.find(g)]


class Data:
    def __init__(self, ba, max_side, holdout, box_lo, box_hi, cache=None, trust=None, erode=None):
        t0 = time.time()
        if cache is not None and Path(cache).is_file():
            state = torch.load(cache, weights_only=False)
            self.refresh_poses(state["meta"], ba, box_lo, box_hi)
            self.cut_regions(state, ba)
            self.see_through(state)
            self.leave_out(state)
            self.load(state, holdout, trust)
            print(f"photos from cache {cache} ({time.time() - t0:.0f} s)", flush=True)
            return
        ba = Path(ba)
        cams = read_cams(ba)
        lo, hi = np.array(box_lo), np.array(box_hi)
        pix, msk, iin, iband = [], [], [], []
        meta = []
        off = 0
        kern = np.ones((31, 31), np.uint8)
        for c in cams:
            im = cv2.imdecode(np.fromfile(str(ba / "dense/images" / c["name"]), np.uint8), cv2.IMREAD_COLOR)
            m = cv2.imread(str(ba / (MASKS or "fusion-masks-orig") / (c["name"] + ".png")), cv2.IMREAD_GRAYSCALE)
            if im is None or m is None:
                continue
            unk = (m == 160).astype(np.uint8) * 255 if MASKS else None
            if MASKS:
                m = np.where(m >= 200, 255, 0).astype(np.uint8)
            if erode is not None:      # the masks are grown about 4 px past the photo's edge: shrink them back (full-res px)
                e = erode[1].get(c["name"], erode[0])
                if e > 0:
                    m = np.where(cv2.distanceTransform((m >= 128).astype(np.uint8), cv2.DIST_L2, 5) > e, 255, 0).astype(np.uint8)
            if im.shape[:2] != (c["h"], c["w"]):
                raise ValueError(f"{c['name']}: image {im.shape[:2]} vs camera {(c['h'], c['w'])}")
            s = min(1.0, max_side / max(c["w"], c["h"]))
            W, H = max(1, round(c["w"] * s)), max(1, round(c["h"] * s))
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA)
            if MASKS:
                m[m == 160] = 161; unk = cv2.resize(unk, (W, H), interpolation=cv2.INTER_AREA) > 8
            C = -c["R"].T @ c["t"]
            onboard = bool(np.all(C > lo - 8) and np.all(C < hi + 8))
            inside = np.flatnonzero(m.ravel() >= 200)
            band = np.flatnonzero(((cv2.dilate((m >= 128).astype(np.uint8), kern) > 0) & (m < 128)).ravel())
            if MASKS:
                m[unk] = 160; u_ = unk.ravel(); inside, band = inside[~u_[inside]], band[~u_[band]]
            if len(inside) < 50:
                continue
            pix.append(torch.from_numpy(np.ascontiguousarray(im).reshape(-1, 3)))
            msk.append(torch.from_numpy(m.ravel().copy()))
            iin.append(torch.from_numpy(inside.astype(np.int32)))
            iband.append(torch.from_numpy(band.astype(np.int32)))
            meta.append(dict(name=c["name"], R=c["R"], C=C, fx=c["fx"] * s, fy=c["fy"] * s, cx=c["cx"] * s, cy=c["cy"] * s,
                             W=W, H=H, off=off, maskcam=not onboard))
            off += W * H
        for m in meta:
            m["hold"] = False
        state = dict(meta=meta, pix=torch.cat(pix), mask=torch.cat(msk), iin=iin, iband=iband)
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, cache)
        self.cut_regions(state, ba)
        self.see_through(state)
        self.leave_out(state)
        self.load(state, holdout, trust)
        print(f"photos loaded ({time.time() - t0:.0f} s)", flush=True)

    @staticmethod
    def cut_regions(state, ba):
        """--cam-override 'tex_exclude' polygons (full-res px): foreground the model lacks (near railings, tarps, mast
        stays, people). No training rays from there (the ship-mask pixel lists lose them; the cache file is not changed)."""
        if not CAM_OVERRIDE:
            return
        full = {c["name"]: c for c in read_cameras(ba)}
        for i, m in enumerate(state["meta"]):
            polys = (CAM_OVERRIDE.get(m["name"]) or {}).get("tex_exclude") or []
            if not polys or m["name"] not in full:
                continue
            s = m["W"] / full[m["name"]]["w"]
            cut = np.zeros((m["H"], m["W"]), np.uint8)
            for p in polys:
                cv2.fillPoly(cut, [np.round(np.array(p, np.float64) * s).astype(np.int32)], 1)
            cut = torch.from_numpy(cut.ravel().astype(bool))
            n0 = len(state["iin"][i])
            state["iin"][i] = state["iin"][i][~cut[state["iin"][i].long()]]
            state["iband"][i] = state["iband"][i][~cut[state["iband"][i].long()]]
            print(f"--cam-override: {n0 - len(state['iin'][i])} of {n0} ship pixels of {m['name'][:60]} left out (foreground)", flush=True)

    @staticmethod
    def see_through(state):
        """--through (tools_ship_through.py, 25 Dec 2026): the photo masks count everything inside the ship's outline as ship, also the sky seen
        straight through the walkways, under the cranes and between bars, so training closed those places. Pixels that surely show the background
        become background (mask 0, see sample_through); pixels that may do are left out (mask value MASK_OFF). The cache file is not changed."""
        if not THROUGH:
            return
        z = np.load(THROUGH["file"]); ix = {str(n): j for j, n in enumerate(z["names"])}; z = {k: z[k] for k in z.files}; held = set(THROUGH["held"])
        mask, n = state["mask"], [0, 0, 0]
        for part in mask.split(50_000_000):
            part[part == MASK_OFF] = MASK_OFF + 1
        state["thr"] = []
        for i, m in enumerate(state["meta"]):
            j = ix.get(m["name"], -1)
            if j < 0 or tuple(z["shape"][j]) != (m["H"], m["W"]):
                continue
            a = z["open_start"][j]; op = torch.from_numpy(z["open_idx"][a:a + z["open_n"][j]].astype(np.int64)); w = z["open_w"][a:a + z["open_n"][j]]
            a = z["unknown_start"][j]; un = torch.from_numpy(z["unknown_idx"][a:a + z["unknown_n"][j]].astype(np.int64))
            if any(m["name"].startswith(h) for h in held):       # kept for the check: not used, only left out
                un, op, w = torch.cat([un, op]), op[:0], w[:0]
            gone = torch.zeros(m["W"] * m["H"], dtype=torch.bool); gone[un] = True; gone[op] = True
            mask[m["off"] + un] = MASK_OFF; mask[m["off"] + op] = 0
            for k in ("iin", "iband"):
                state[k][i] = state[k][i][~gone[state[k][i].long()]]
            if len(op):
                state["thr"].append((i, op, w))
            n[0] += len(op); n[1] += len(un); n[2] += len(op) > 0
        print(f"see-through pixels {THROUGH['file']}: {n[0]} in {n[2]} photos show the background straight through the ship, {n[1]} more may do and are left out"
              + (f"; shots kept for the check: {', '.join(sorted(held))}" if held else ""), flush=True)

    @staticmethod
    def refresh_poses(meta, ba, box_lo, box_hi):
        """The cache keeps pixels and masks; poses and focal lengths always come from the BA folder, so a re-adjusted
        camera set (tools_sym_ba.py) uses the same cache. No-op for the BA the cache was built from. --cam-override poses
        are put in here too."""
        cams = {c["name"]: c for c in read_cams(ba)}
        lo, hi = np.array(box_lo), np.array(box_hi)
        dr, dc, n = 0.0, 0.0, 0
        for m in meta:
            c = cams.get(m["name"])
            if c is None:
                continue
            s = m["W"] / c["w"]
            C = -c["R"].T @ c["t"]
            dr = max(dr, float(np.linalg.norm(c["R"] - m["R"]))); dc = max(dc, float(np.linalg.norm(C - m["C"])))
            m.update(R=c["R"], C=C, fx=c["fx"] * s, fy=c["fy"] * s, cx=c["cx"] * s, cy=c["cy"] * s,
                     maskcam=not bool(np.all(C > lo - 8) and np.all(C < hi + 8)))
            n += 1
        if dr > 1e-9 or dc > 1e-6:
            print(f"camera poses from {ba} (not the cache): {n} photos, largest change {dr * 1000:.1f} mrad / {dc * 100:.1f} cm", flush=True)

    @staticmethod
    def leave_out(state):
        """--mask-dir: pixels of which the photos disagree whether they show the ship (value 160) give no outline and no colour"""
        if MASKS:
            n = 0
            for part in state["mask"].split(50_000_000):
                if not THROUGH:
                    part[part == MASK_OFF] = MASK_OFF + 1
                k = part == 160; n += int(k.sum()); part[k] = MASK_OFF
            print(f"masks from {MASKS}: {n / 1e6:.1f} M pixels unknown, left out", flush=True)

    def load(self, state, holdout, trust=None, mask_max=0.1, drop_min=0.6):
        """trust: {photo name: share of hull points that the photo's mask wrongly puts outside} (tools_photo_trust).
        Above mask_max the photo's outline is not used (ship partly hidden by cranes, piers, shore); above drop_min the
        photo is not used at all (wrong camera pose or the mask is of another object)."""
        meta, iin, iband = state["meta"], state["iin"], state["iband"]
        names = sorted(m["name"] for m in meta)
        hold = {names[i] for i in range(0, len(names), holdout)} if holdout else set()
        trust = trust or {}
        for m in meta:
            m["hold"] = m["name"] in hold
            m["rate"] = trust.get(m["name"], 0.0)
            m["maskcam_ok"] = m["maskcam"] and m["rate"] <= mask_max
            m["drop"] = m["rate"] > drop_min
        self.meta = meta
        n = len(meta)
        t = lambda key, dt=torch.float32: torch.tensor([m[key] for m in meta], dtype=dt, device=DEV)
        self.fx, self.fy, self.cx, self.cy = t("fx"), t("fy"), t("cx"), t("cy")
        self.W, self.H, self.off = t("W", torch.long), t("H", torch.long), t("off", torch.long)
        self.maskcam = t("maskcam_ok", torch.bool)
        self.hold = t("hold", torch.bool)
        self.drop = t("drop", torch.bool)
        self.Rt = torch.tensor(np.array([m["R"].T for m in meta]), dtype=torch.float32, device=DEV)   # camera -> world
        self.Rw = torch.tensor(np.array([m["R"] for m in meta]), dtype=torch.float32, device=DEV)     # world -> camera
        self.C = torch.tensor(np.array([m["C"] for m in meta]), dtype=torch.float32, device=DEV)
        self.pix = Colours(state["pix"], state["mask"], [m["off"] for m in meta], (iin, iband)) if LEAN else state["pix"].to(DEV)
        self.mask = state["mask"].to(DEV)
        self.cnt_in = torch.tensor([len(a) for a in iin], device=DEV)
        self.cnt_band = torch.tensor([len(a) for a in iband], device=DEV)
        self.off_in = torch.cumsum(torch.cat([torch.zeros(1, device=DEV, dtype=torch.long), self.cnt_in[:-1]]), 0)
        self.off_band = torch.cumsum(torch.cat([torch.zeros(1, device=DEV, dtype=torch.long), self.cnt_band[:-1]]), 0)
        packed = Runs if LEAN else (lambda a: a.to(DEV))
        self.in_flat = packed(torch.cat(iin + [torch.zeros(1, dtype=torch.int32)]))          # int32: half the memory
        self.band_flat = packed(torch.cat(iband + [torch.zeros(1, dtype=torch.int32)]))
        thr = [(i, a, w) for i, a, w in state.get("thr", []) if not meta[i]["hold"] and not meta[i]["drop"]]
        if thr:
            self.thr_i = torch.cat([torch.full((len(a),), i, dtype=torch.long) for i, a, _ in thr]).to(DEV); self.thr_flat = torch.cat([a for _, a, _ in thr]).to(DEV)
            w = np.concatenate([w for _, _, w in thr]).astype(np.float64); self.thr_w = torch.tensor(w / w.sum(), dtype=torch.float32, device=DEV)
        self.train_ids = torch.nonzero(~self.hold & ~self.drop).squeeze(1)
        self.carve_ids = torch.nonzero(~self.hold & ~self.drop & self.maskcam).squeeze(1)
        print(f"{n} photos ({int(self.hold.sum())} held out, {int(self.drop.sum())} dropped, "
              f"{int((self.maskcam & ~self.drop).sum())} with mask loss), {self.pix.shape[0] / 1e6:.0f} M pixels on the GPU", flush=True)

    def sample(self, n_img, n_per):
        """Rays of n_img random training photos: half inside the ship mask, a quarter in a 15 px band around it,
        a quarter anywhere in the photo (photos taken from outside the ship; on-board photos: all inside)."""
        ids = self.train_ids[torch.randint(len(self.train_ids), (n_img,), device=DEV)].repeat_interleave(n_per)
        slot = torch.arange(n_img * n_per, device=DEV) % n_per
        mc = self.maskcam[ids]
        band = (slot >= n_per // 2) & (slot < 3 * n_per // 4) & mc & (self.cnt_band[ids] > 0)
        anywhere = (slot >= 3 * n_per // 4) & mc
        r = torch.rand(len(ids), device=DEV)
        k_in = torch.minimum((r * self.cnt_in[ids]).long(), self.cnt_in[ids] - 1)
        k_band = torch.minimum((r * self.cnt_band[ids]).long(), (self.cnt_band[ids] - 1).clamp(min=0))
        W = self.W[ids]
        k_any = torch.minimum((r * W * self.H[ids]).long(), W * self.H[ids] - 1)
        flat = torch.where(band, self.band_flat[self.off_band[ids] + k_band].long(), self.in_flat[self.off_in[ids] + k_in].long())
        flat = torch.where(anywhere, k_any, flat)
        row, col = flat // W, flat % W
        rgb = self.pix[self.off[ids] + flat].float() / 255
        m = self.mask[self.off[ids] + flat].float() / 255
        o, d = self.rays(ids, col.float() + 0.5, row.float() + 0.5)
        return o, d, rgb, m, ids

    def sample_through(self, n):
        """n rays through pixels that show the background straight through the ship: nothing may stand there"""
        k = torch.multinomial(self.thr_w, n, replacement=True)
        ids, flat = self.thr_i[k], self.thr_flat[k]
        u = (flat % self.W[ids]).float() + torch.rand(n, device=DEV); v = (flat // self.W[ids]).float() + torch.rand(n, device=DEV)
        o, d = self.rays(ids, u, v)
        return o, d, self.pix[self.off[ids] + flat].float() / 255, torch.zeros(n, device=DEV), ids

    def set_deck(self, photos, zones, pad=0.05):
        """--deck-photos: photos {name: [zone names]} that show a deck; zones {zone: [x0, x1, |y| max, z0, z1]} (BA m).
        Marks each photo's decks and, for each marked training photo and deck, the deck box projected into the photo
        (the whole photo when the camera is at or inside the box). Returns the number of photo/deck pairs."""
        self.zone_names = [z for z in zones if not z.startswith("_")]
        self.zone_box = torch.tensor([zones[z] for z in self.zone_names], dtype=torch.float32, device=DEV)
        self.deck_of = torch.zeros(len(self.meta), len(self.zone_names), dtype=torch.bool, device=DEV)
        pairs = []
        for i, m in enumerate(self.meta):
            for z in photos.get(m["name"], []):
                if z not in self.zone_names:
                    continue
                self.deck_of[i, self.zone_names.index(z)] = True
                if m["hold"] or m["drop"]:
                    continue
                x0, x1, ym, z0, z1 = zones[z]
                pc = (np.array([[x, y, h] for x in (x0, x1) for y in (-ym, ym) for h in (z0, z1)]) - m["C"]) @ np.asarray(m["R"]).T
                if np.any(pc[:, 2] < 0.5):
                    box = (0.0, float(m["W"]), 0.0, float(m["H"]))
                else:
                    u = m["fx"] * pc[:, 0] / pc[:, 2] + m["cx"]; v = m["fy"] * pc[:, 1] / pc[:, 2] + m["cy"]
                    pu, pv = pad * (u.max() - u.min()), pad * (v.max() - v.min())
                    box = (max(0.0, u.min() - pu), min(float(m["W"]), u.max() + pu), max(0.0, v.min() - pv), min(float(m["H"]), v.max() + pv))
                    if box[1] - box[0] < 2 or box[3] - box[2] < 2:
                        continue                                  # the deck is not in this photo
                pairs.append((i,) + tuple(box))
        self.deck_pairs = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=DEV)
        self.deck_box = torch.tensor([p[1:] for p in pairs], dtype=torch.float32, device=DEV).reshape(-1, 4)
        return len(pairs)

    def sample_deck(self, n, cand=48):
        """Up to n extra rays from the marked deck photos: random pixels inside the ship mask that fall in the photo's
        projected deck box. None if there are none."""
        if n <= 0 or len(self.deck_pairs) == 0:
            return None
        k = torch.randint(len(self.deck_pairs), (max(1, n // 8),), device=DEV)
        ids = self.deck_pairs[k].repeat_interleave(cand)
        box = self.deck_box[k].repeat_interleave(cand, 0)
        r = torch.rand(len(ids), device=DEV)
        k_in = torch.minimum((r * self.cnt_in[ids]).long(), self.cnt_in[ids] - 1)
        flat = self.in_flat[self.off_in[ids] + k_in].long()
        W = self.W[ids]
        u, v = (flat % W).float() + 0.5, (flat // W).float() + 0.5
        sel = torch.nonzero((u >= box[:, 0]) & (u <= box[:, 1]) & (v >= box[:, 2]) & (v <= box[:, 3])).squeeze(1)
        if len(sel) == 0:
            return None
        if len(sel) > n:
            sel = sel[torch.randperm(len(sel), device=DEV)[:n]]
        ids, flat, u, v = ids[sel], flat[sel], u[sel], v[sel]
        rgb = self.pix[self.off[ids] + flat].float() / 255
        m = self.mask[self.off[ids] + flat].float() / 255
        o, d = self.rays(ids, u, v)
        return o, d, rgb, m, ids

    def set_zone_pool(self, path):
        """--zone-pool (tools_shipsdf_zones.py): pixels of the full-size photos that show the detailed areas, in groups (area x photo)
        with a drawing weight each. Held-out and dropped photos give none."""
        z = np.load(path); ix = {m["name"]: i for i, m in enumerate(self.meta)}; names = [str(n) for n in z["names"]]
        gp, gw = z["g_photo"], z["g_w"].astype(np.float64)
        use = np.array([names[p] in ix and not self.meta[ix[names[p]]]["hold"] and not self.meta[ix[names[p]]]["drop"] for p in gp]) & (z["g_n"] > 0)
        i = np.array([ix[names[p]] for p in gp[use]]); fx = z["fx"][gp[use]]
        self.zg_i = torch.tensor(i, device=DEV); self.zg_w = torch.tensor(gw[use] / gw[use].sum(), dtype=torch.float32, device=DEV)
        self.zg_a = torch.tensor(z["g_start"][use], device=DEV); self.zg_n = torch.tensor(z["g_n"][use], device=DEV)
        self.zg_s = self.fx[self.zg_i] / torch.tensor(fx, dtype=torch.float32, device=DEV)          # full-size pixel -> pixel of this run
        self.zp_uv = torch.from_numpy(z["uv"].astype(np.int16)).to(DEV); self.zp_rgb = torch.from_numpy(z["rgb"]).to(DEV)
        if THROUGH:                                        # pixels that show (or may show) the background through the ship give no colour of the ship
            uv, rgb, n2 = [], [], []
            for g in range(len(self.zg_i)):
                a, b = int(self.zg_a[g]), int(self.zg_a[g] + self.zg_n[g]); j = self.zg_i[g]
                q = torch.floor((self.zp_uv[a:b].float() + 0.5) * self.zg_s[g]).long()
                f = q[:, 1].clamp(max=int(self.H[j]) - 1) * self.W[j] + q[:, 0].clamp(max=int(self.W[j]) - 1)
                k = self.mask[self.off[j] + f] >= 128
                uv.append(self.zp_uv[a:b][k]); rgb.append(self.zp_rgb[a:b][k]); n2.append(int(k.sum()))
            n0 = int(self.zg_n.sum()); self.zp_uv, self.zp_rgb = torch.cat(uv), torch.cat(rgb); self.zg_n = torch.tensor(n2, device=DEV)
            self.zg_a = torch.cumsum(self.zg_n, 0) - self.zg_n; self.zg_w = self.zg_w * (self.zg_n > 20); self.zg_w = self.zg_w / self.zg_w.sum()
            print(f"detailed areas: {n0 - len(self.zp_uv)} of {n0} full-size pixels left out, they show (or may show) the background through the ship", flush=True)
        return len(np.unique(i)), int(use.sum()), len(self.zp_uv)

    def sample_zones(self, n):
        """n extra rays through full-size pixels of the detailed areas (colour loss only)"""
        g = torch.multinomial(self.zg_w, n, replacement=True)
        k = self.zg_a[g] + torch.minimum((torch.rand(n, device=DEV) * self.zg_n[g]).long(), self.zg_n[g] - 1)
        ids, uv = self.zg_i[g], (self.zp_uv[k].float() + 0.5) * self.zg_s[g, None]
        o, d = self.rays(ids, uv[:, 0], uv[:, 1])
        return o, d, self.zp_rgb[k].float() / 255, torch.ones(n, device=DEV), ids

    def rays(self, ids, u, v):
        dc = torch.stack([(u - self.cx[ids]) / self.fx[ids], (v - self.cy[ids]) / self.fy[ids], torch.ones_like(u)], -1)
        d = torch.einsum("nij,nj->ni", self.Rt[ids], dc)
        d = d / d.norm(dim=-1, keepdim=True)
        o = (self.C[ids] - CENTER.to(DEV)) / SCALE
        return o, d

    def carve_votes(self, P, chunk=64):
        """For BA-frame points P: number of mask photos that see each point, and how many put it outside the mask."""
        cids = self.carve_ids
        nvis = torch.zeros(len(P), device=DEV); nout = torch.zeros(len(P), device=DEV)
        for c0 in range(0, len(cids), chunk):
            cid = cids[c0:c0 + chunk]
            X = torch.einsum("cij,nj->cni", self.Rw[cid], P) - torch.einsum("cij,cj->ci", self.Rw[cid], self.C[cid])[:, None]
            z = X[..., 2]
            zs = torch.where(z > 0.1, z, torch.ones_like(z))
            u = self.fx[cid, None] * X[..., 0] / zs + self.cx[cid, None]
            v = self.fy[cid, None] * X[..., 1] / zs + self.cy[cid, None]
            iu, iv = torch.floor(u).long(), torch.floor(v).long()
            W, H = self.W[cid, None], self.H[cid, None]
            vis = (z > 0.1) & (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
            val = self.mask[self.off[cid, None] + torch.where(vis, iv.clamp(min=0) * W + iu.clamp(min=0), torch.zeros_like(iu))]
            nvis += vis.sum(0); nout += (vis & (val < 64)).sum(0)
        return nvis, nout


# ----------------------------------------------------------------------------------------------- model
class HashGrid(nn.Module):
    """Multi-resolution hash encoding (Instant-NGP), all levels in one table and one gather."""
    keep = 0            # so many of the coarsest levels stay as they are for the loss at hand, see local_only()

    def __init__(self, L=16, F=2, log2T=19, base=16, finest=2048):
        super().__init__()
        b = math.exp(math.log(finest / base) / max(L - 1, 1))
        self.res = [int(math.floor(base * b ** l)) for l in range(L)]
        self.L, self.F, self.T = L, F, 2 ** log2T
        self.emb = nn.Parameter(torch.empty(L * self.T, F).uniform_(-1e-4, 1e-4))
        self.register_buffer("off", OFF8.clone())
        self.register_buffer("r", torch.tensor(self.res, dtype=torch.float32))
        self.register_buffer("rp1", torch.tensor([r + 1 for r in self.res]))
        self.register_buffer("dense", torch.tensor([(r + 1) ** 3 <= self.T for r in self.res]))
        self.register_buffer("lvl_off", torch.arange(L) * self.T)
        self.n_active = L
        self.set_masks()

    def set_masks(self):
        """table size of every level (from lvl_off, so tables may differ per level, see grown())"""
        end = torch.cat([self.lvl_off[1:], torch.tensor([self.emb.shape[0]], device=self.lvl_off.device)])
        self.register_buffer("tmask", end - self.lvl_off - 1, persistent=False)

    @classmethod
    def like(cls, sd, prefix):
        """an empty grid with the levels and table sizes of a saved one"""
        g = cls.__new__(cls); nn.Module.__init__(g)
        g.res = [int(v) for v in sd[prefix + "r"].tolist()]; g.L, g.F, g.T = len(g.res), sd[prefix + "emb"].shape[1], 0
        g.emb = nn.Parameter(torch.zeros(sd[prefix + "emb"].shape, device=sd[prefix + "emb"].device))
        for k in ("off", "r", "rp1", "dense", "lvl_off"):
            g.register_buffer(k, sd[prefix + k].clone())
        g.n_active = g.L; g.set_masks()
        return g

    def grown(self, r_min, log2T, extra=()):
        """The same grid with room for more detail (25 Dec 2026). At ~5 cm the ship's surface needs some 5 million cells, the tables have
        524,288 entries: ten places share one. The levels of r_min cells and more get tables of 2^log2T entries; every old entry is
        repeated, so nothing changes until places that shared an entry learn apart. `extra`: finer levels, starting at zero."""
        big, size, at = 2 ** log2T, [], self.lvl_off.tolist() + [self.emb.shape[0]]
        old = [b - a for a, b in zip(at[:-1], at[1:])]
        size = [max(t, big) if r >= r_min and not d else t for r, t, d in zip(self.res, old, self.dense.tolist())] + [big] * len(extra)
        dev, res = self.emb.device, self.res + [int(r) for r in extra]
        off = torch.tensor([0] + size[:-1], device=dev).cumsum(0)
        emb = torch.cat([self.emb.data[at[l]:at[l + 1]].repeat(size[l] // old[l], 1) for l in range(self.L)]
                        + [torch.zeros(big, self.F, device=dev) for _ in extra])
        return HashGrid.like({"r": torch.tensor(res, dtype=torch.float32, device=dev), "rp1": torch.tensor([r + 1 for r in res], device=dev), "off": self.off,
                              "dense": torch.cat([self.dense, torch.zeros(len(extra), dtype=torch.bool, device=dev)]), "lvl_off": off, "emb": emb}, "").filled(emb)

    def filled(self, emb):
        self.emb.data = emb
        return self

    def forward(self, x):            # x in [0, 1)^3
        x = x.clamp(0, 1 - 1e-6)
        xs = x[:, None, :] * self.r[None, :, None]                       # N, L, 3
        x0 = torch.floor(xs)
        w = xs - x0
        c = x0.long()[:, :, None, :] + self.off[None, None]              # N, L, 8, 3
        rp1 = self.rp1[None, :, None]
        dense_idx = c[..., 0] + c[..., 1] * rp1 + c[..., 2] * rp1 * rp1
        hash_idx = (c[..., 0] ^ (c[..., 1] * 2654435761) ^ (c[..., 2] * 805459861)) & self.tmask[None, :, None]
        idx = torch.where(self.dense[None, :, None], dense_idx, hash_idx) + self.lvl_off[None, :, None]
        f = self.emb.index_select(0, idx.reshape(-1)).view(x.shape[0], self.L, 8, self.F)
        ww = torch.where(self.off[None, None].bool(), w[:, :, None, :], 1 - w[:, :, None, :])
        wt = ww[..., 0] * ww[..., 1] * ww[..., 2]                        # explicit product: .prod() backward is very slow
        out = (f * wt[..., None]).sum(2)                                 # N, L, F
        if self.n_active < self.L:
            out = out * (torch.arange(self.L, device=x.device) < self.n_active)[None, :, None]
        if self.keep and torch.is_grad_enabled():
            out = torch.cat([out[:, :self.keep].detach(), out[:, self.keep:]], 1)
        return out.reshape(x.shape[0], -1)


def mlp(n_in, n_out, hidden=64, act=None):
    act = act or (lambda: nn.Softplus(beta=100))
    m = nn.Sequential(nn.Linear(n_in, hidden), act(), nn.Linear(hidden, hidden), act(), nn.Linear(hidden, n_out))
    nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
    return m


@contextlib.contextmanager
def local_only(model, cell):
    """--air-local (25 Dec 2026): inside this block a loss changes only the shape detail kept in cells of at most `cell` m, right where its places are.
    The rules for open space and lines of sight push one way only, and harder than the checked points pull. Through the parts that all places share (the
    small network behind the tables, the coarse tables) they sank the whole ship's surface by 2.5 to 5 cm. cell = 0: no difference."""
    if not cell:
        yield
        return
    ps = [p for n, p in model.named_parameters() if p.requires_grad and n not in ("grid.emb", "grid_s.emb")]
    gs = [g for g in (model.grid, model.grid_s) if g is not None]
    for p in ps: p.requires_grad_(False)
    for g in gs: g.keep = sum(2 * SCALE / r > cell for r in g.res)
    try:
        yield
    finally:
        for p in ps: p.requires_grad_(True)
        for g in gs: g.keep = 0


def widened(lin, at, n):
    """the linear layer with 2 n more inputs before input `at`, weighted like the 2 inputs before them (which leaves the output as it was as long
    as the new inputs are zero)"""
    new = nn.Linear(lin.in_features + 2 * n, lin.out_features).to(lin.weight.device)
    new.weight.data = torch.cat([lin.weight.data[:, :at], lin.weight.data[:, at - 2:at].repeat(1, n), lin.weight.data[:, at:]], 1)
    new.bias.data = lin.bias.data.clone()
    return new


class ShipSDF(nn.Module):
    def __init__(self, n_img, box_lo, box_hi, feat=15, app=8):
        super().__init__()
        self.grid = HashGrid(16, 2, 19, 16, 2048)          # symmetric fine geometry, ~5 cm finest
        self.agrid = HashGrid(8, 2, 17, 8, 256)            # non-symmetric coarse correction, ~0.4 m finest
        self.cgrid = HashGrid(12, 2, 18, 16, 1024)         # colour (port and starboard differ: letters)
        self.g = mlp(self.grid.L * 2 + 3, 1 + feat)
        self.h = mlp(self.agrid.L * 2 + 3, 1)
        self.c = mlp(self.cgrid.L * 2 + feat + 3 + 3 + app, 3, act=nn.ReLU)
        self.app = nn.Embedding(n_img, app); nn.init.zeros_(self.app.weight)
        self.variance = nn.Parameter(torch.tensor(0.3))
        self.s_floor = 0.0                                              # --s-floor: lower bound on inv_s
        self.bend = nn.Parameter(torch.zeros(3))          # mirror plane y = b0 + b1 x + b2 x^2 (normalized); 0 = the plane y = 0
        self.cam_rot = nn.Parameter(torch.zeros(n_img, 3)) # per-photo small rotation (tanh-bounded, see --pose)
        # smooth mirror (--mirror-eps): |y| -> sqrt(y^2 + e^2) - e, so the mirrored field has no kink on the centreline
        self.register_buffer("mirror_eps", torch.zeros(()))        # normalized units; 0 = plain |y|
        self.meps = 0.0
        # --dist-map: runs 35-37 had shrunk their distances to a third near the surface; s -> s + a s / sqrt(s^2 + b^2) stretches them back and leaves the surface where it is
        self.register_buffer("dist_map", torch.zeros(2)); self.dmap = None        # a, b in normalized units; 0 = off
        # --sym-zone: box (BA metres: on, x0, x1, z0, z1, |y| min) where the asymmetric correction is switched off
        self.register_buffer("sym_zone", torch.zeros(6))
        self.szone = None
        # --sides: zones (BA metres: x0, x1, z0, z1) where port and starboard each have their own fine detail; starboard's
        # own grid starts as a copy of the shared one (own_sides), so nothing changes until the photos and points say so
        self.register_buffer("side_zones", torch.zeros(0, 4))
        self.grid_s = None
        self.asym_on = True
        lo = (torch.tensor(box_lo) - CENTER) / SCALE; hi = (torch.tensor(box_hi) - CENTER) / SCALE
        self.register_buffer("lo", lo); self.register_buffer("hi", hi)
        # starting shape: a box a little inside the volume, open at the bottom (waterline cut)
        sl = (torch.tensor([1.0, -10.5, box_lo[2] - 5]) - CENTER) / SCALE
        sh = (torch.tensor([103.0, 10.5, 36.0]) - CENTER) / SCALE
        self.register_buffer("sc", (sl + sh) / 2); self.register_buffer("sh", (sh - sl) / 2)

    def box_sdf(self, p):
        q = (p - self.sc).abs() - self.sh
        return q.clamp(min=0).norm(dim=-1) + q.max(-1).values.clamp(max=0)

    def geometry(self, p, union=True):
        """sdf, feature, asymmetric part for normalized points p (N x 3); union=False: the network alone, without the
        prior solid."""
        yc = self.bend[0] + self.bend[1] * p[:, 0] + self.bend[2] * p[:, 0] * p[:, 0]
        u = p[:, 1] - yc
        ay = torch.sqrt(u * u + self.meps ** 2) - self.meps if self.meps > 0 else u.abs()
        ps = torch.stack([p[:, 0], ay, p[:, 2]], -1)
        fe = self.grid((ps + 1) / 2)
        if self.grid_s is not None:
            a = self.side_weight(p, u)
            i = torch.nonzero(a > 0).squeeze(1)
            if len(i):
                d = self.grid_s((ps[i] + 1) / 2) - fe[i]
                fe = fe.index_add(0, i, a[i, None] * d)
        out = self.g(torch.cat([fe, ps], -1))
        if self.asym_on:
            h = self.h(torch.cat([self.agrid((p + 1) / 2), p], -1))[:, 0]
            if self.szone is not None:          # mirror-symmetric zone (outer midship hull): no asymmetric correction
                x0, x1, z0, z1, ym = self.szone
                px, ay_, pz = p[:, 0] * SCALE + CENTER_F[0], (p[:, 1] * SCALE + CENTER_F[1]).abs(), p[:, 2] * SCALE + CENTER_F[2]
                ramp = lambda t: ((t + 0.25) / 0.5).clamp(0, 1)
                k = ramp(px - x0) * ramp(x1 - px) * ramp(pz - z0) * ramp(z1 - pz) * ramp(ay_ - ym)
                h = h * (1 - k)
        else:
            h = torch.zeros_like(out[:, 0])
        s = self.box_sdf(p) + out[:, 0] + h
        if self.dmap is not None:
            s = s + self.dmap[0] * s / torch.sqrt(s * s + self.dmap[1] ** 2)
        if union and hasattr(self, "prior_grid"):
            s = torch.minimum(s, self.prior_sdf(p))
        return s, out[:, 1:], h

    def side_weight(self, p, u):
        """--sides: 1 where the fine detail comes from starboard's own grid, 0 where from the shared one (port, and both
        sides outside the zones); 1 m wide transitions at the zone edges and across the centreline."""
        X = p[:, 0] * SCALE + CENTER_F[0]; Z = p[:, 2] * SCALE + CENTER_F[2]
        k = torch.zeros_like(X)
        for x0, x1, z0, z1 in self.zones_f:
            t = torch.minimum(torch.minimum(X - x0, x1 - X), torch.minimum(Z - z0, z1 - Z))
            k = torch.maximum(k, (t + 0.5).clamp(0, 1))
        return k * (0.5 - u * SCALE).clamp(0, 1)

    def own_sides(self, zones, copy=True):
        """--sides: give starboard its own fine detail in these zones [(x0, x1, z0, z1), ...]; copy: start from the shared one"""
        dev = self.lo.device
        self.side_zones = torch.tensor([[float(v) for v in z] for z in zones], dtype=torch.float32, device=dev).reshape(-1, 4)
        self.zones_f = [tuple(float(v) for v in z) for z in zones]
        self.grid_s = HashGrid(16, 2, 19, 16, 2048).to(dev)
        if copy:
            self.grid_s.load_state_dict(self.grid.state_dict())
        self.grid_s.n_active = self.grid.n_active

    def more_sides(self, zones, steps=1200, batch=65536, n=3000000, seed=0):
        """Other or more zones for a run that has its own sides already. Starboard's own grid only knows its old zones, so it is
        first fitted: in the old zones it stays what it was, in the new ones it becomes the shared detail. The surface does not
        change by this (checked and printed); from there each side learns its own."""
        dev, old = self.lo.device, [tuple(z) for z in self.zones_f]
        gen = torch.Generator(device=dev); gen.manual_seed(seed)
        keep = self.grid_s.emb.detach().clone()

        def weight(p, zz):
            z0 = self.zones_f; self.zones_f = zz
            a = self.side_weight(p, torch.full_like(p[:, 0], -1.0)); self.zones_f = z0
            return a

        def shared_and_own(p):
            ps = torch.stack([p[:, 0], p[:, 1].abs(), p[:, 2]], -1)
            return self.grid((ps + 1) / 2), self.grid_s((ps + 1) / 2)

        with torch.no_grad():                             # places near the surface in all zones, starboard side
            vol = torch.tensor([(z[1] - z[0] + 1) * (min(z[3], 40.0) - z[2] + 1) for z in zones])
            P = []
            while sum(len(q) for q in P) < n:
                k = torch.multinomial(vol, batch * 4, replacement=True).tolist()
                z = torch.tensor(zones, dtype=torch.float32, device=dev)[k]
                r = torch.rand(len(z), 3, device=dev, generator=gen)
                X = torch.stack([z[:, 0] - 0.5 + r[:, 0] * (z[:, 1] - z[:, 0] + 1), -10.0 * r[:, 1], z[:, 2] - 0.5 + r[:, 2] * (z[:, 3] - z[:, 2] + 1)], -1)
                p = (X - CENTER.to(dev)) / SCALE
                p = p[self.net_sdf(p).abs() * SCALE < 0.7]
                P.append(p)
                if len(P) > 400: break
            P = torch.cat(P)[:n]
            probe = P[torch.randperm(len(P), device=dev, generator=gen)[:40000]]
            before = self.net_sdf(probe)
        opt = torch.optim.Adam([self.grid_s.emb], lr=5e-3, betas=(0.9, 0.99), eps=1e-15)
        cur = self.grid_s.emb
        for it in range(steps):
            opt.param_groups[0]["lr"] = 5e-3 * 0.05 ** (it / max(steps, 1))
            p = P[torch.randint(len(P), (batch,), device=dev, generator=gen)]
            with torch.no_grad():
                a0, a1 = weight(p, old), weight(p, zones)
                fit = cur.data; cur.data = keep           # the old own detail, read through the same grid
                g, s_old = shared_and_own(p)
                cur.data = fit
                t = g + (a0 / a1.clamp(min=1e-3)).clamp(max=1)[:, None] * (s_old - g)
            f = self.grid_s((torch.stack([p[:, 0], p[:, 1].abs(), p[:, 2]], -1) + 1) / 2)
            loss = ((f - t) ** 2 * a1[:, None]).sum(-1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        self.side_zones = torch.tensor([[float(v) for v in z] for z in zones], dtype=torch.float32, device=dev).reshape(-1, 4)
        self.zones_f = [tuple(float(v) for v in z) for z in zones]
        with torch.no_grad():
            d = (self.net_sdf(probe) - before).abs() * SCALE * 100
            inold = torch.stack([(probe[:, 0] * SCALE + CENTER_F[0] > z[0]) & (probe[:, 0] * SCALE + CENTER_F[0] < z[1]) & (probe[:, 2] * SCALE + CENTER_F[2] > z[2]) & (probe[:, 2] * SCALE + CENTER_F[2] < z[3]) for z in old]).any(0)
            q = lambda v: f"{float(v.median()):.2f} cm (median), {float(torch.quantile(v[:1000000], 0.9)):.2f} cm (90 %)" if len(v) else "-"
            print(f"starboard's own detail carried over to more zones: the surface moved {q(d[inold])} in the old zones, {q(d[~inold])} in the new ones ({len(P)} places, {steps} steps)", flush=True)
        self.grid_s.emb.grad = None

    def grow(self, geo=None, col=None):
        """--grow-geo / --grow-col "r_min,log2T[,finer levels]": more room for detail, see HashGrid.grown()"""
        for spec, names, net in ((geo, ("grid", "grid_s"), self.g), (col, ("cgrid",), self.c)):
            if not spec:
                continue
            v = [int(q) for q in spec.split(",")]
            at = getattr(self, names[0]).L * 2
            for n in names:
                if getattr(self, n) is not None:
                    setattr(self, n, getattr(self, n).grown(v[0], v[1], v[2:]))
            if v[2:]:
                net[0] = widened(net[0], at, len(v) - 2)
            g = getattr(self, names[0])
            print(f"{names[0]}: {g.L} levels, finest {2 * SCALE / g.res[-1] * 100:.1f} cm, tables of 2^{v[1]} entries from {2 * SCALE / v[0] * 100:.0f} cm cells down, "
                  f"{sum(getattr(self, n).emb.numel() for n in names if getattr(self, n) is not None) / 1e6:.0f} million numbers", flush=True)

    def sdf(self, p):
        return self.geometry(p)[0]

    def net_sdf(self, p):
        """the network's own distance (no prior union)"""
        return self.geometry(p, union=False)[0]

    def set_prior(self, grid, org, step, air=None):
        """Solid prior: signed distance grid (nx, ny, nz) in BA metres (negative inside), voxel [0,0,0] centred at org;
        air: optional bool grid of the same shape, deck air that must stay empty."""
        dev = self.lo.device
        g = torch.as_tensor(np.asarray(grid, dtype=np.float32) if not torch.is_tensor(grid) else grid, dtype=torch.float32, device=dev)
        dhw = getattr(self, "_prior_dhw", False)
        if not dhw:
            g = g.permute(2, 1, 0).contiguous()          # stored as (nz, ny, nx)
        self.register_buffer("prior_grid", g)
        if air is not None:
            a = torch.as_tensor(np.asarray(air) if not torch.is_tensor(air) else air, device=dev).to(torch.uint8)
            self.register_buffer("prior_air", a if dhw else a.permute(2, 1, 0).contiguous())
        self.register_buffer("prior_org", torch.as_tensor(np.asarray(org, dtype=np.float32), device=dev).reshape(3))
        self.register_buffer("prior_step", torch.as_tensor(float(step), dtype=torch.float32, device=dev).reshape(()))

    def prior_sdf(self, p):
        """Prior distance (normalized units) at normalized points p; +inf where there is no prior.  Trilinear by hand:
        grid_sample has no second derivative, and the eikonal term needs one."""
        X = p * SCALE + CENTER.to(p.device)
        g = self.prior_grid                                   # (nz, ny, nx)
        nz, ny, nx = g.shape
        u = (X - self.prior_org) / self.prior_step            # voxel coordinates (x, y, z)
        lim = torch.tensor([nx - 1, ny - 1, nz - 1], dtype=u.dtype, device=u.device)
        inb = ((u >= 0) & (u <= lim)).all(-1)
        uc = torch.minimum(torch.maximum(u, torch.zeros_like(u)), lim - 1e-3)
        i0 = uc.detach().floor().long()
        f = uc - i0.to(uc.dtype)
        ix, iy, iz = i0[:, 0], i0[:, 1], i0[:, 2]
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        c = lambda dx, dy, dz: g[iz + dz, iy + dy, ix + dx]
        c0 = (c(0, 0, 0) * (1 - fx) + c(1, 0, 0) * fx) * (1 - fy) + (c(0, 1, 0) * (1 - fx) + c(1, 1, 0) * fx) * fy
        c1 = (c(0, 0, 1) * (1 - fx) + c(1, 0, 1) * fx) * (1 - fy) + (c(0, 1, 1) * (1 - fx) + c(1, 1, 1) * fx) * fy
        v = c0 * (1 - fz) + c1 * fz
        ok = inb & (v < 1.0)
        return torch.where(ok, v / SCALE, torch.full_like(v, float("inf")))

    def air_at(self, X):
        """Deck air (bool) at BA points X (nearest voxel); False where there is none."""
        if not hasattr(self, "prior_air"):
            return torch.zeros(len(X), dtype=torch.bool, device=X.device)
        nz, ny, nx = self.prior_air.shape
        i = torch.round((X - self.prior_org) / self.prior_step).long()
        ok = (i >= 0).all(-1) & (i[:, 0] < nx) & (i[:, 1] < ny) & (i[:, 2] < nz)
        i = torch.where(ok[:, None], i, torch.zeros_like(i))
        return ok & (self.prior_air[i[:, 2], i[:, 1], i[:, 0]] > 0)

    def set_sym_zone(self, vals):
        self.sym_zone.copy_(torch.tensor([1.0] + [float(v) for v in vals]))
        self.szone = tuple(float(v) for v in vals)

    def set_mirror_eps(self, metres):
        self.mirror_eps.fill_(float(metres) / SCALE)
        self.meps = float(self.mirror_eps)

    def load_state_dict(self, sd, strict=True, **kw):
        if "prior_grid" in sd and not hasattr(self, "prior_grid"):
            self._prior_dhw = True
            self.set_prior(sd["prior_grid"], sd["prior_org"].cpu().numpy(), float(sd["prior_step"]), sd.get("prior_air"))
            self._prior_dhw = False
        if "mirror_eps" not in sd:                        # runs before --mirror-eps: plain |y|
            sd = dict(sd); sd["mirror_eps"] = torch.zeros((), device=self.mirror_eps.device)
        if "dist_map" not in sd:                          # runs before --dist-map
            sd = dict(sd); sd["dist_map"] = torch.zeros(2, device=self.mirror_eps.device)
        if "sym_zone" not in sd:                          # runs before --sym-zone
            sd = dict(sd); sd["sym_zone"] = torch.zeros(6, device=self.mirror_eps.device)
        if "side_zones" not in sd:                        # runs before --sides
            sd = dict(sd); sd["side_zones"] = torch.zeros(0, 4, device=self.mirror_eps.device)
        if len(sd["side_zones"]):
            if self.grid_s is None or len(self.side_zones) != len(sd["side_zones"]):
                self.own_sides(sd["side_zones"].tolist(), copy=False)
        elif self.grid_s is not None:                     # a run without its own sides is loaded into a model that has them
            sd = dict(sd); sd["side_zones"] = self.side_zones
            for k in [k for k in sd if k.startswith("grid.")]:
                sd["grid_s." + k[5:]] = sd[k]
        for k, net in (("grid", self.g), ("grid_s", None), ("agrid", self.h), ("cgrid", self.c)):      # a run with bigger tables or finer levels (--grow-*)
            g = getattr(self, k)
            if g is not None and k + ".emb" in sd and (g.emb.shape != sd[k + ".emb"].shape or g.L != len(sd[k + ".r"])):
                dev = g.emb.device; setattr(self, k, HashGrid.like(sd, k + ".").to(dev))
                w = sd[{"grid": "g", "agrid": "h", "cgrid": "c"}.get(k, "g") + ".0.weight"]
                if net is not None and net[0].weight.shape != w.shape:
                    net[0] = nn.Linear(w.shape[1], w.shape[0]).to(dev)
        res = super().load_state_dict(sd, strict=strict, **kw)
        self.meps = float(self.mirror_eps)
        self.dmap = tuple(float(v) for v in self.dist_map) if float(self.dist_map[0]) > 0 else None
        self.szone = tuple(float(v) for v in self.sym_zone[1:]) if float(self.sym_zone[0]) > 0 else None
        self.zones_f = [tuple(z) for z in self.side_zones.tolist()]
        return res

    def sdf_grad(self, p):
        with torch.enable_grad():
            p = p.detach().requires_grad_(True)
            s, feat, h = self.geometry(p)
            g = torch.autograd.grad(s, p, torch.ones_like(s), create_graph=True)[0]
        return s, feat, h, g

    def color(self, p, n, d, feat, ids):
        x = torch.cat([self.cgrid((p + 1) / 2), feat, n, d, self.app(ids)], -1)
        return torch.sigmoid(self.c(x))

    def inv_s(self):
        return torch.exp(self.variance * 10).clamp(max(1e-6, self.s_floor), 1e6)


# ----------------------------------------------------------------------------------------------- rendering
def ray_box(o, d, lo, hi):
    ds = torch.where(d >= 0, d.clamp(min=1e-9), d.clamp(max=-1e-9))
    t0, t1 = (lo - o) / ds, (hi - o) / ds
    near = torch.minimum(t0, t1).amax(-1).clamp(min=1e-3)
    far = torch.maximum(t0, t1).amin(-1)
    return near, far, far > near + 1e-4


def sample_pdf(bins, weights, n):
    w = weights + 1e-5
    pdf = w / w.sum(-1, keepdim=True)
    cdf = torch.cat([torch.zeros_like(pdf[:, :1]), torch.cumsum(pdf, -1)], -1)
    u = torch.linspace(0.5 / n, 1 - 0.5 / n, n, device=bins.device).expand(cdf.shape[0], n).contiguous()
    i = torch.searchsorted(cdf, u, right=True)
    lo_i, hi_i = (i - 1).clamp(min=0), i.clamp(max=cdf.shape[1] - 1)
    c0, c1 = torch.gather(cdf, 1, lo_i), torch.gather(cdf, 1, hi_i)
    b0, b1 = torch.gather(bins, 1, lo_i), torch.gather(bins, 1, hi_i)
    den = torch.where(c1 - c0 < 1e-5, torch.ones_like(c0), c1 - c0)
    return b0 + (u - c0) / den * (b1 - b0)


def up_sample(z, sdf, n, inv_s):
    prev_s, next_s = sdf[:, :-1], sdf[:, 1:]
    prev_z, next_z = z[:, :-1], z[:, 1:]
    mid = (prev_s + next_s) * 0.5
    cos = (next_s - prev_s) / (next_z - prev_z + 1e-5)
    cos = torch.minimum(torch.cat([torch.zeros_like(cos[:, :1]), cos[:, :-1]], -1), cos).clamp(-1e3, 0)
    dist = next_z - prev_z
    pc = torch.sigmoid((mid - cos * dist * 0.5) * inv_s)
    nc = torch.sigmoid((mid + cos * dist * 0.5) * inv_s)
    alpha = (pc - nc + 1e-5) / (pc + 1e-5)
    wts = alpha * torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha + 1e-7], -1), -1)[:, :-1]
    return sample_pdf(z, wts, n).detach()


def render(model, o, d, ids, n_coarse=48, n_up=16, steps=3, cos_anneal=1.0, perturb=True, color=True):
    near, far, hit = ray_box(o, d, model.lo, model.hi)
    o, d, ids, near, far = o[hit], d[hit], ids[hit], near[hit], far[hit]
    B = o.shape[0]
    t = torch.linspace(0, 1, n_coarse, device=o.device)[None].expand(B, n_coarse)
    if perturb:
        t = (t + (torch.rand_like(t) - 0.5) / (n_coarse - 1)).clamp(0, 1).sort(-1).values
    z = near[:, None] + (far - near)[:, None] * t
    with torch.no_grad():
        sdf = model.sdf((o[:, None] + d[:, None] * z[..., None]).reshape(-1, 3)).view(B, -1)
        for i in range(steps):
            nz = up_sample(z, sdf, n_up, UP_BASE * 2 ** i)
            ns = model.sdf((o[:, None] + d[:, None] * nz[..., None]).reshape(-1, 3)).view(B, -1)
            z, order = torch.cat([z, nz], -1).sort(-1)
            sdf = torch.gather(torch.cat([sdf, ns], -1), 1, order)
    dists = z[:, 1:] - z[:, :-1]
    dists = torch.cat([dists, dists[:, -1:]], -1)
    mid = z + dists * 0.5
    pts = (o[:, None] + d[:, None] * mid[..., None]).reshape(-1, 3)
    s, feat, h, g = model.sdf_grad(pts)
    dirs = d[:, None].expand(B, mid.shape[1], 3).reshape(-1, 3)
    true_cos = (dirs * g).sum(-1)
    iter_cos = -(Fn.relu(-true_cos * 0.5 + 0.5) * (1 - cos_anneal) + Fn.relu(-true_cos) * cos_anneal)
    dz = dists.reshape(-1)
    inv_s = model.inv_s()
    pc = torch.sigmoid((s - iter_cos * dz * 0.5) * inv_s)
    nc = torch.sigmoid((s + iter_cos * dz * 0.5) * inv_s)
    alpha = ((pc - nc + 1e-5) / (pc + 1e-5)).view(B, -1).clamp(0, 1)
    w = alpha * torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha + 1e-7], -1), -1)[:, :-1]
    out = dict(hit=hit, opacity=w.sum(-1), grad=g, h=h, weights=w, depth=(w * mid).sum(-1), sdf=s, pts=pts.detach(), mid=mid)
    if color:
        nrm = g / (g.norm(dim=-1, keepdim=True) + 1e-6)
        rgb = model.color(pts, nrm, dirs, feat, ids[:, None].expand(B, mid.shape[1]).reshape(-1)).view(B, -1, 3)
        out["rgb"] = (w[..., None] * rgb).sum(1)
    return out


# ----------------------------------------------------------------------------------------------- checked lines of sight
class Sight:
    """--sight-npz (25 Dec 2026): lines of sight from photos to checked points (X, photo, how far before the point the line ends, m). Nothing solid may
    stand in them. A film a few cm thick in front of a recess is hardly ever met by places drawn at random along 100 m of line, so every now and then the
    lines are followed through the present model, and the ones that run into something are worked on right there. One wrong point must not drill a hole into
    a good plate: a block only counts when lines to 3 different points from 2 different photos run into the same place (25 cm). A line is only good to a few
    cm sideways, so one that just brushes an edge (less than `graze` deep, in and out on the same side) is left alone; a thin film (out on the other side)
    always counts. Places once opened are remembered and held open. The pull per line stays the same however few lines are blocked."""

    def __init__(self, path, data, blo, bhi, margin=0.005, graze=0.04, share=600000):
        z = np.load(path); ix = {m["name"]: i for i, m in enumerate(data.meta) if not m["hold"] and not m["drop"]}; ph = np.array([ix.get(str(n), -1) for n in z["names"]])[z["photo"]]; k = ph >= 0
        self.X = torch.tensor(z["X"][k], dtype=torch.float32, device=DEV); self.m = torch.tensor(z["m"][k], dtype=torch.float32, device=DEV); self.C = data.C[torch.tensor(ph[k], device=DEV)]
        self.L = (self.X - self.C).norm(dim=-1); self.d = (self.X - self.C) / self.L[:, None]; near, _, ok = ray_box(self.C, self.d, blo, bhi); self.near = torch.where(ok, near, self.L); self.at = None; self.n0 = None
        self.ph = torch.tensor(ph[k], device=DEV); self.pt = torch.unique(torch.round(self.X * 1000).long(), dim=0, return_inverse=True)[1]
        self.margin, self.graze, self.share = margin, graze, share; self.A = torch.full_like(self.L, float("nan")); self.B = self.A.clone(); self.old = torch.zeros(0, dtype=torch.long, device=DEV)

    @torch.no_grad()
    def follow(self, model, most=1.5, back=12.0, chunk=100000, tight=None):
        """where the lines (at most `share` of them, drawn anew every time) first run into something solid and where they leave it again; blocks thicker than `most` m are left alone (a wrong match, or something the photo did not show)"""
        c0 = CENTER.to(DEV); f = lambda P: torch.cat([model.sdf((a - c0) / SCALE) * SCALE for a in P.split(chunk)]); N = len(self.L); A, B, G = (torch.full_like(self.L, float("nan")) for _ in range(3))
        sub = torch.arange(N, device=DEV) if N <= self.share else torch.randperm(N, device=DEV)[:self.share]
        for k in sub.split(400000):
            X, d, C, L = self.X[k], self.d[k], self.C[k], self.L[k]; n = torch.cat([sdf_normal(model, (a - c0) / SCALE)[1] for a in X.split(chunk)]); end = L - self.m[k] / (n * d).sum(-1).abs().clamp(min=0.2)
            s = torch.maximum(self.near[k] + 0.05, L - back); a, b = torch.full_like(s, float("nan")), torch.full_like(s, float("nan")); on = s < end; solid = torch.zeros_like(on); deep = torch.zeros_like(s)
            for _ in range(400):
                i = torch.nonzero(on).squeeze(1)
                if not len(i): break
                v = f(C[i] + d[i] * s[i, None]); into = (v < 0) & ~solid[i]; out = (v >= 0) & solid[i]; a[i[into]] = s[i[into]]; solid[i[into]] = True; b[i[out]] = s[i[out]]; on[i[out]] = False; deep[i] = torch.minimum(deep[i], v)
                s[i] = s[i] + (v.abs() * 0.8).clamp(min=0.015, max=1.0); on[i] &= s[i] < end[i]
            q = solid & torch.isnan(b); b[q] = end[q]; A[k], B[k], G[k] = a, b, deep
        bad = torch.isfinite(A); at = torch.nonzero(bad & (B - A < most)).squeeze(1); a, b = A[at], B[at]
        if len(at):
            nrm = lambda t: torch.cat([sdf_normal(model, (q - c0) / SCALE)[1] for q in (self.C[at] + self.d[at] * t[:, None]).split(chunk)])
            good = (G[at] < -self.graze) | ((nrm(a) * nrm(b)).sum(-1) < 0); at, a, b = at[good], a[good], b[good]
        if len(at):
            P = self.C[at] + self.d[at] * ((a + b) / 2)[:, None]; good = torch.zeros(len(at), dtype=torch.bool, device=DEV)
            for sh in (0.0, 0.125):              # two grids of 25 cm, shifted by half a cell, so that a place on a border is not cut in two
                g = torch.unique(torch.floor((P + sh) / 0.25).long(), dim=0, return_inverse=True)[1]; m = int(g.max()) + 1
                many = lambda v: torch.bincount(torch.unique(torch.stack([g, v], 1), dim=0)[:, 0], minlength=m)
                pts_ = many(self.pt[at])[g]; good_ = (pts_ >= 3) & (many(self.ph[at])[g] >= 2)
                if tight is not None: good_ &= pts_ > tight.near(P)      # more tight points on the spot than points seen through it: the plate is real, the lines are wrong
                good |= good_
            at, a, b = at[good], a[good], b[good]
        self.at = at; self.A[at], self.B[at] = a, b; now = torch.zeros(N, dtype=torch.bool, device=DEV); now[at] = True; self.old = torch.nonzero(torch.isfinite(self.A) & ~now).squeeze(1)
        if self.n0 is None: self.n0 = max(1, len(at))
        return len(sub), int(bad.sum()), len(at), float((b - a).median()) if len(at) else 0.0

    def loss(self, model, n):
        tot = torch.zeros((), device=DEV)
        for at in (self.at, self.old):           # blocked now; opened earlier
            if at is not None and len(at):
                i = at[torch.randint(len(at), (n // 2,), device=DEV)]; t = self.A[i] - 0.02 + torch.rand(len(i), device=DEV) * (self.B[i] - self.A[i] + 0.04)
                tot = tot + Fn.relu(self.margin - model.sdf((self.C[i] + self.d[i] * t[:, None] - CENTER.to(DEV)) / SCALE) * SCALE).mean() * min(2.0, len(at) / self.n0)
        return tot


class Tight:
    """--air-points (25 Dec 2026): the tightest checked points, and how far the model's surface lies from them around any place. The open space consists of 10 cm
    cells crossed by lines that are good to a few cm, so it reaches into real walls and pushed the surface 6 cm too deep next to open cells. Now the
    points have the last word: an open cell whose middle lies behind the surface the points around it show is left alone."""

    def __init__(self, P, step=0.1):
        self.P, self.step = P, step; self.lo = P.min(0).values - 2 * step; self.dim = ((P.max(0).values - self.lo) / step).long() + 3
        self.cell, self.inv = torch.unique(self.key(((P - self.lo) / step).floor().long()), return_inverse=True)

    def key(self, i): return (i[:, 0] * self.dim[1] + i[:, 1]) * self.dim[2] + i[:, 2]

    @torch.no_grad()
    def refresh(self, model, chunk=100000):
        s = torch.cat([model.sdf((a - CENTER.to(DEV)) / SCALE) * SCALE for a in self.P.split(chunk)]); ok = s.abs() < 0.25
        self.sum = torch.zeros(len(self.cell), device=DEV).index_add(0, self.inv[ok], s[ok]); self.cnt = torch.bincount(self.inv[ok], minlength=len(self.cell)).float()

    @torch.no_grad()
    def near(self, X):
        """number of points whose surface passes through each place: within 15 cm of it (27 cells of 10 cm), the model's surface less than 25 cm away from them"""
        return self.around(X)[1]

    @torch.no_grad()
    def offset(self, X):
        """mean signed distance (m, + = the surface lies behind them) of the points in the 27 cells of 10 cm around each place; nan where there are none"""
        tot, cnt = self.around(X)
        return torch.where(cnt > 0, tot / cnt.clamp(min=1), torch.full_like(tot, float("nan")))

    def around(self, X):
        g = ((X - self.lo) / self.step).floor().long(); tot, cnt = torch.zeros(len(X), device=DEV), torch.zeros(len(X), device=DEV)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    q = g + torch.tensor([dx, dy, dz], device=DEV); ok = ((q >= 0) & (q < self.dim)).all(1); k = self.key(q); j = torch.searchsorted(self.cell, k).clamp(max=len(self.cell) - 1); hit = ok & (self.cell[j] == k)
                    tot += self.sum[j] * hit; cnt += self.cnt[j] * hit
        return tot, cnt


# ----------------------------------------------------------------------------------------------- patches between photos
class GreyPool:
    """--ncc (25 Dec 2026): the ship in every photo at full size, in grey, for comparing small patches between photos (0.5 GB for 498 photos)."""

    def __init__(self, ba, data, box_lo, box_hi, cache=None, threads=3):
        cams = {c["name"]: c for c in read_cams(ba)}
        n = len(data.meta); names = [m["name"] for m in data.meta]
        self.cam = [cams.get(k) for k in names]
        full = lambda k: torch.tensor([float(c[k]) if c is not None else 1.0 for c in self.cam], dtype=torch.float32, device=DEV)
        self.fx, self.fy, self.cx, self.cy = full("fx"), full("fy"), full("cx"), full("cy")
        st = torch.load(cache, weights_only=False) if cache is not None and Path(cache).is_file() else None
        if st is None or st["names"] != names:
            from concurrent.futures import ThreadPoolExecutor
            B = np.array([[x, y, z] for x in (box_lo[0], box_hi[0]) for y in (box_lo[1], box_hi[1]) for z in (box_lo[2], box_hi[2])], float)

            def one(i):
                c, m = self.cam[i], data.meta[i]
                if c is None or m["drop"]:
                    return (0, 0, 1, 1, np.zeros(1, np.uint8))
                im = cv2.imdecode(np.fromfile(str(Path(ba) / "dense/images" / c["name"]), np.uint8), cv2.IMREAD_GRAYSCALE)
                h, w = im.shape; q = B @ np.asarray(c["R"]).T + np.asarray(c["t"]); x0, y0, x1, y1 = 0, 0, w, h
                if (q[:, 2] > 1).all():
                    u, v = c["fx"] * q[:, 0] / q[:, 2] + c["cx"], c["fy"] * q[:, 1] / q[:, 2] + c["cy"]
                    x0, y0, x1, y1 = int(np.clip(u.min() - 12, 0, w - 2)), int(np.clip(v.min() - 12, 0, h - 2)), int(np.clip(u.max() + 12, 2, w)), int(np.clip(v.max() + 12, 2, h))
                    a = data.mask[int(data.off[i]):int(data.off[i]) + int(data.W[i]) * int(data.H[i])].view(int(data.H[i]), int(data.W[i])) >= 128     # only where the ship is
                    if bool(a.any()):
                        ys, xs = torch.nonzero(a.any(1)).squeeze(1), torch.nonzero(a.any(0)).squeeze(1); f = w / int(data.W[i])
                        x0, y0 = max(x0, int(int(xs[0]) * f) - 12), max(y0, int(int(ys[0]) * f) - 12); x1, y1 = max(x0 + 2, min(x1, int((int(xs[-1]) + 1) * f) + 12)), max(y0 + 2, min(y1, int((int(ys[-1]) + 1) * f) + 12))
                a = im[y0:y1, x0:x1]
                return (x0, y0, a.shape[1], a.shape[0], np.ascontiguousarray(a).ravel()) if min(a.shape) > 1 else (0, 0, 1, 1, np.zeros(1, np.uint8))
            with ThreadPoolExecutor(threads) as ex:
                R = list(ex.map(one, range(n)))
            st = dict(names=names, box=torch.tensor([r[:4] for r in R]), pix=torch.from_numpy(np.concatenate([r[4] for r in R])))
            if cache is not None:
                torch.save(st, cache)
        b = st["box"].to(DEV); self.x0, self.y0, self.w, self.h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        self.off = torch.cumsum(self.w * self.h, 0) - self.w * self.h; self.pix = st["pix"].to(DEV)

    def sample(self, j, u, v):
        """grey values (0-255) of photos j (n) at full-size pixel places u, v (n, k); and which of them lie inside the picture"""
        w, h = self.w[j][:, None], self.h[j][:, None]
        x, y = u - 0.5 - self.x0[j][:, None], v - 0.5 - self.y0[j][:, None]
        ok = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1) & (w > 1)
        x, y = torch.where(ok, x, torch.zeros_like(x)), torch.where(ok, y, torch.zeros_like(y))
        xi, yi = torch.minimum(x.detach().floor().long(), (w - 2).clamp(min=0)), torch.minimum(y.detach().floor().long(), (h - 2).clamp(min=0))
        i = self.off[j][:, None] + yi * w + xi; fx, fy = x - xi, y - yi
        g = lambda k: self.pix[k.clamp(max=len(self.pix) - 1)].float()
        return (g(i) * (1 - fx) + g(i + 1) * fx) * (1 - fy) + (g(i + w) * (1 - fx) + g(i + w + 1) * fx) * fy, ok


class SeenFrom:
    """a coarse copy of the surface's distance field (every 15 cm), to see quickly which photos see a place"""

    def __init__(self, lo, hi, step=0.15):
        self.lo, self.step = lo.clone(), step; self.n = torch.ceil((hi - lo) / step).long() + 1; self.g = None

    @torch.no_grad()
    def refresh(self, model, chunk=100000):
        nx, ny, nz = (int(v) for v in self.n); g = torch.empty(nx * ny * nz, dtype=torch.float16, device=DEV)
        for a in range(0, len(g), chunk):
            k = torch.arange(a, min(a + chunk, len(g)), device=DEV)
            P = self.lo + torch.stack([k // (ny * nz), (k // nz) % ny, k % nz], -1).float() * self.step
            g[k] = (model.sdf((P - CENTER.to(DEV)) / SCALE) * SCALE).clamp(-5, 5).to(torch.float16)
        self.g = g

    @torch.no_grad()
    def free(self, X, d, start=0.35, far=14.0, n=44, deep=0.1):
        """is the way from X along d (unit vectors) open: nothing more than `deep` m solid between start and far"""
        t = torch.linspace(start, far, n, device=DEV); P = X[..., None, :] + d[..., None, :] * t[:, None]
        i = torch.round((P - self.lo) / self.step).long(); ok = ((i >= 0) & (i < self.n)).all(-1); i = torch.minimum(i.clamp(min=0), self.n - 1)
        v = self.g[(i[..., 0] * self.n[1] + i[..., 1]) * self.n[2] + i[..., 2]]
        return (torch.where(ok, v, torch.ones_like(v)) > -deep).all(-1)


def patch_loss(model, data, pool, seen, r, o, d, d0, ids, use, wrot=None, half=4, n_src=8, n_try=24, best=4, detail=False, shift=0.0, wide=0.0):
    """Small patches compared between photos right at the surface. Where a ray first meets the surface (place and direction both follow the
    network), the patch of (2 half + 1)^2 full-size pixels around it is laid on the tangent plane and looked up in up to n_src other photos that
    see the place from some 30 degrees further round; the likeness (normalized correlation, so light and exposure do not matter) of the `best` ones counts. o, d: rays (normalized
    space, unit), d0: directions before the small photo rotation `wrot` (per ray), use: rays to take."""
    B = len(o)
    s, z, g = r["sdf"].view(B, -1), r["mid"], r["grad"].view(B, -1, 3)
    cr = (s[:, :-1] > 0) & (s[:, 1:] <= 0); i = cr.float().argmax(1); k = torch.nonzero(use & cr.any(1) & (r["opacity"].detach() > 0.5)).squeeze(1)
    if len(k) < 8:
        return torch.zeros((), device=DEV), None
    i, o, d, d0, ids = i[k], o[k], d[k], d0[k], ids[k]; a, b = s[k, i], s[k, i + 1]; f = a / (a - b).clamp(min=1e-9)
    t = z[k, i] * (1 - f) + z[k, i + 1] * f + shift / SCALE; X = (o + d * t[:, None]) * SCALE + CENTER.to(DEV)
    n = g[k, i] * (1 - f[:, None]) + g[k, i + 1] * f[:, None]; n = n / (n.norm(dim=-1, keepdim=True) + 1e-6)
    loss, info = patch_compare(data, pool, seen, X, n, d0, ids, wrot, half, n_src, n_try, best, wide)
    info["of"] = len(k)
    return loss, dict(info, k=k) if detail else {q: info[q] for q in ("n", "of", "ncc")}


def patch_compare(data, pool, seen, X, n, d0, ids, wrot=None, half=4, n_src=8, n_try=24, best=4, wide=0.0):
    """see patch_loss: X, n surface places (BA metres) and normals, d0 the direction of the ray through them in photo ids, wide: share of the
    patches taken twice as wide (every second pixel): they still find the place when the surface is further off"""
    src, good, tried = patch_photos(data, pool, seen, X.detach(), n.detach(), ids, n_src, n_try)
    st = torch.where(torch.rand(len(ids), 1, device=DEV) < wide, 2.0, 1.0)
    ncc, ok, sa = patch_likeness(data, pool, X, n, d0, ids, src, good, wrot, half, st)
    val, _ = torch.where(ok, ncc, torch.full_like(ncc, -1.0)).topk(min(best, ncc.shape[1]), 1); cnt = val.detach() > 0.05            # photos that do not see the place, or another state of the ship: not counted
    conf = ((sa - 2) / 4).clamp(0, 1) * (cnt.sum(1) >= 2)
    per = ((1 - val) * cnt).sum(1) / cnt.sum(1).clamp(min=1); loss = (per * conf).sum() / conf.sum().clamp(min=1)
    return loss, dict(n=int((conf > 0).sum()), ncc=float(((1 - per.detach()) * conf).sum() / conf.sum().clamp(min=1e-6)), X=X.detach(), nrm=n.detach(), conf=conf, val=val.detach(), ok=ok, tried=tried, sa=sa)


@torch.no_grad()
def patch_photos(data, pool, seen, Xd, nd, ids, n_src=8, n_try=24, start=0.35, face=0.3, look=(30.0, 15.0, 65.0), deep=0.1):
    """photos to compare the place Xd (normal nd, seen by photo ids) with: they see it, from 2.5-look[2] degrees further round (best look[0]), at about the same scale"""
    P = data.train_ids; C = data.C[P]
    q = torch.einsum("pij,npj->npi", data.Rw[P], Xd[:, None] - C[None]); zc = q[..., 2]; zs = zc.clamp(min=0.3)
    u, v = data.fx[P] * q[..., 0] / zs + data.cx[P], data.fy[P] * q[..., 1] / zs + data.cy[P]; W, H = data.W[P], data.H[P]
    ok = (zc > 0.3) & (u > 6) & (v > 6) & (u < W - 6) & (v < H - 6)
    ok &= data.mask[data.off[P] + torch.where(ok, v.long() * W + u.long(), torch.zeros_like(W))] >= 200
    e = C[None] - Xd[:, None]; dist = e.norm(dim=-1); e = e / dist[..., None]; ok &= (e * nd[:, None]).sum(-1) > face
    back = (data.C[ids] - Xd); dr = back.norm(dim=-1); ang = torch.rad2deg(torch.arccos(((back / dr[:, None])[:, None] * e).sum(-1).clamp(-1, 1)))
    ratio = (pool.fx[P] / dist) / (pool.fx[ids] / dr)[:, None]; ok &= (ang > 2.5) & (ang < look[2]) & (ratio > 0.5) & (ratio < 2.2)
    like = (torch.exp(-((ang - look[0]) / look[1]) ** 2) + 0.1) * ratio.clamp(max=1.0); rank = torch.where(ok, like * torch.rand_like(like), torch.full_like(like, -1.0))
    top, j = rank.topk(min(n_try, rank.shape[1]), 1); e = torch.gather(e, 1, j[..., None].expand(-1, -1, 3))
    fr = (top > 0) & seen.free(Xd[:, None], e, start=start, deep=deep); top, m = torch.where(fr, top, torch.full_like(top, -1.0)).topk(n_src, 1)
    return P[torch.gather(j, 1, m)], top > 0, (top > 0).sum(1)


def patch_likeness(data, pool, X, n, d0, ids, src, good, wrot=None, half=4, st=1.0):
    """likeness (normalized correlation) of the patch around the ray's pixel, laid on the plane through X with normal n, in each of the photos src (N, K)"""
    with torch.no_grad():
        dc = torch.einsum("nij,nj->ni", data.Rw[ids], d0)                     # the ray's own pixel, full size
        ur, vr = pool.fx[ids] * dc[:, 0] / dc[:, 2] + pool.cx[ids], pool.fy[ids] * dc[:, 1] / dc[:, 2] + pool.cy[ids]
        w_ = torch.arange(-half, half + 1, device=DEV).float(); dv, du = torch.meshgrid(w_, w_, indexing="ij"); U, V = ur[:, None] + st * du.reshape(-1), vr[:, None] + st * dv.reshape(-1)
        A, inA = pool.sample(ids, U, V); A = A - A.mean(1, keepdim=True); sa = (A.pow(2).mean(1) + 1e-3).sqrt()
        rays = torch.stack([(U - pool.cx[ids][:, None]) / pool.fx[ids][:, None], (V - pool.cy[ids][:, None]) / pool.fy[ids][:, None], torch.ones_like(U)], -1)
        rays = torch.einsum("nij,nkj->nki", data.Rt[ids], rays)
    if wrot is not None:
        rays = rays + torch.cross(wrot[ids][:, None].expand_as(rays), rays, dim=-1)
    den = (rays * n[:, None]).sum(-1); flat = (den.abs() / rays.norm(dim=-1) > 0.12).all(1)
    tau = ((X - data.C[ids]) * n).sum(-1)[:, None] / torch.where(den.abs() < 1e-3, torch.full_like(den, 1e-3), den); Y = data.C[ids][:, None] + rays * tau[..., None]      # patch on the tangent plane
    K, S2 = src.shape[1], U.shape[1]; sj = src.reshape(-1); y = Y[:, None].expand(-1, K, -1, -1).reshape(-1, S2, 3) - data.C[sj][:, None]
    if wrot is not None:
        y = y - torch.cross(wrot[sj][:, None].expand_as(y), y, dim=-1)
    q = torch.einsum("nij,nkj->nki", data.Rw[sj], y); zq = q[..., 2].clamp(min=0.2)
    D, inD = pool.sample(sj, pool.fx[sj][:, None] * q[..., 0] / zq + pool.cx[sj][:, None], pool.fy[sj][:, None] * q[..., 1] / zq + pool.cy[sj][:, None])
    D = D - D.mean(1, keepdim=True); sd = (D.pow(2).mean(1) + 1e-3).sqrt(); a_ = A[:, None].expand(-1, K, -1).reshape(-1, S2)
    ncc = ((a_ * D).mean(1) / (sa[:, None].expand(-1, K).reshape(-1) * sd + 0.5)).view(-1, K)
    return ncc, good & inD.all(1).view(-1, K) & (sd.view(-1, K) > 1.0) & (inA.all(1) & flat)[:, None], sa


# ----------------------------------------------------------------------------------------------- training
def sdf_normal(model, p):
    """SDF value and unit normal (no graph kept) for normalized points p."""
    with torch.enable_grad():
        p = p.detach().requires_grad_(True)
        s = model.sdf(p)
        g = torch.autograd.grad(s.sum(), p)[0]
    return s.detach(), g / (g.norm(dim=-1, keepdim=True) + 1e-6)


def load_ties(ba, names, box_lo, box_hi, max_err=2.0, min_track=3, px_sigma=0.8, drop_scenes=()):
    """BA tie points inside the box: positions, depth uncertainty (m, from distance, focal length and the widest
    triangulation angle of the track) and observations (tie index, photo index in names). Ties seen only by photos whose
    names start with one of drop_scenes are left out (triangulated inside one video scene with a wrong camera path)."""
    inp = Path(ba) / "realityscan/input"
    lines = [l for l in open(inp / "images.txt", encoding="utf-8").read().splitlines() if not l.startswith("#")]
    id2name = {}
    for line in lines[0::2]:
        p = line.split(maxsplit=9)
        if len(p) >= 10:
            id2name[int(p[0])] = p[9].strip()
    cams = {c["name"]: c for c in read_cams(ba)}
    centre = {n: -c["R"].T @ c["t"] for n, c in cams.items()}
    idx = {n: i for i, n in enumerate(names)}
    lo, hi = np.array(box_lo) + 0.3, np.array(box_hi) - 0.3
    P, sig, op, oc = [], [], [], []
    for line in open(inp / "points3D.txt", encoding="utf-8"):
        if line.startswith("#"):
            continue
        p = line.split()
        if float(p[7]) > max_err or (len(p) - 8) // 2 < min_track:
            continue
        X = np.array([float(v) for v in p[1:4]])
        if not (np.all(X > lo) and np.all(X < hi)):
            continue
        obs = [n for n in (id2name.get(int(v)) for v in p[8::2]) if n in cams]
        if len(obs) < 2:
            continue
        if drop_scenes and all(n.startswith(tuple(drop_scenes)) for n in obs):
            continue
        C = np.array([centre[n] for n in obs])
        v = X - C
        d = np.linalg.norm(v, axis=1)
        v = v / d[:, None]
        ang = math.acos(float(np.clip(v @ v.T, -1, 1).min()))
        lateral = float(np.median(d * px_sigma / np.array([cams[n]["fx"] for n in obs])))
        k = len(P)
        P.append(X); sig.append(lateral / max(math.sin(ang), 0.02))
        for n in obs:
            if n in idx:
                op.append(k); oc.append(idx[n])
    return np.array(P), np.array(sig), np.array(op), np.array(oc)


def sym_fix_y(P, fix, ramp=(6.5, 7.5)):
    """--sym-fix: move outer points (|y| past ramp) sideways by -delta(x, z), the centre offset of the outer surfaces
    measured from port/stbd point pairs (scratchpad delta_field.py), so both sides sit at their mean half-breadth."""
    xs, zs, D = fix["xs"], fix["zs"], fix["delta"]
    P = np.asarray(P, dtype=np.float64)
    ix = np.clip((P[:, 0] - xs[0]) / (xs[1] - xs[0]), 0, len(xs) - 1.0001); iz = np.clip((P[:, 2] - zs[0]) / (zs[1] - zs[0]), 0, len(zs) - 1.0001)
    i0, j0 = ix.astype(int), iz.astype(int); fx, fz = ix - i0, iz - j0
    d = (D[i0, j0] * (1 - fx) * (1 - fz) + D[i0 + 1, j0] * fx * (1 - fz) + D[i0, j0 + 1] * (1 - fx) * fz + D[i0 + 1, j0 + 1] * fx * fz)
    w = np.clip((np.abs(P[:, 1]) - ramp[0]) / (ramp[1] - ramp[0]), 0, 1)
    Q = P.copy(); Q[:, 1] -= d * w
    return Q


def bend_y(model, x):
    """Sideways offset (m) of the mirror plane at BA x (m); differentiable."""
    xn = (x - float(CENTER[0])) / SCALE
    return (model.bend[0] + model.bend[1] * xn + model.bend[2] * xn * xn) * SCALE


@torch.no_grad()
def enclosed_points(model, blo, bhi, below, step=0.25):
    """Grid points of the lower hull (z < below) with ship further out at the same x and z (both sides). They must be
    inside: photos only see the outside, so without this the model stays a hollow shell."""
    xs = torch.arange(float(blo[0]) + step / 2, float(bhi[0]), step, device=DEV)
    ys = torch.arange(step / 2, float(bhi[1]), step, device=DEV)
    zs = torch.arange(float(blo[2]) + step / 2, below, step, device=DEV)
    G = torch.stack(torch.meshgrid(xs, ys, zs, indexing="ij"), -1)
    # 50k points per chunk: a 200k chunk takes +2 GB with all 16 levels (scratchpad chunk_mem.py), on top of the step's graph
    s = torch.cat([model.sdf((q - CENTER.to(DEV)) / SCALE) for q in G.reshape(-1, 3).split(50_000)]).reshape(G.shape[:3])
    inside = (s < 0).int()
    further = torch.flip(torch.cummax(torch.flip(inside, [1]), 1).values, [1]).bool()      # inside here or further out
    further = torch.cat([further[:, 1:], torch.zeros_like(further[:, :1])], 1)               # strictly further out
    P = G[further]
    Pm = P.clone(); Pm[:, 1] = 2 * bend_y(model, P[:, 0]) - P[:, 1]                         # mirror image (bent plane)
    return torch.cat([P, Pm])


# ----------------------------------------------------------------------------------------------- line of sight
DM = 256          # depth maps: DM x DM rays over each whole photo (pixels need not be square)


@torch.no_grad()
def grid_sdf(model, lo, hi, step, chunk=500_000):
    """SDF in metres on the grid lo + i * step (i = 0, 1, ...). Returns G (nx, ny, nz) and its origin."""
    axes = [torch.arange(float(lo[k]), float(hi[k]) + 1e-6, step, device=DEV) for k in range(3)]
    P = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    c = CENTER.to(DEV)
    G = torch.cat([model.sdf((q - c) / SCALE) for q in P.split(chunk)]) * SCALE
    return G.view(*[len(a) for a in axes]), torch.tensor([float(v) for v in lo], device=DEV)


def grid_at(G, org, step, P):
    """Trilinear value of grid G (origin org, spacing step) at points P (metres)."""
    n = torch.tensor(G.shape, device=DEV, dtype=torch.float32)
    g = ((P - org) / step / (n - 1) * 2 - 1)[:, [2, 1, 0]]
    return Fn.grid_sample(G[None, None], g.view(1, -1, 1, 1, 3), mode="bilinear", padding_mode="border",
                          align_corners=True).view(-1)


def vis_cams(R, C, fx, fy, cx, cy, W, H):
    return dict(R=R, C=C, fx=fx, fy=fy, cx=cx, cy=cy, W=W.float(), H=H.float())


@torch.no_grad()
def depth_maps(G, org, step, cams, batch=48, max_iter=500):
    """Distance along each camera ray to the first surface of grid G (sphere tracing; inf = no hit), DM x DM rays per
    camera. A camera inside the model (taken from inside the bridge) sees from where its rays leave the solid."""
    n = len(cams["C"])
    lo = org; hi = org + (torch.tensor(G.shape, device=DEV, dtype=torch.float32) - 1) * step
    out = torch.full((n, DM, DM), float("inf"), device=DEV)
    a = (torch.arange(DM, device=DEV, dtype=torch.float32) + 0.5) / DM
    for c0 in range(0, n, batch):
        cid = torch.arange(c0, min(n, c0 + batch), device=DEV)
        u = (a[None, None, :] * cams["W"][cid, None, None]).expand(-1, DM, DM)
        v = (a[None, :, None] * cams["H"][cid, None, None]).expand(-1, DM, DM)
        dc = torch.stack([(u - cams["cx"][cid, None, None]) / cams["fx"][cid, None, None],
                          (v - cams["cy"][cid, None, None]) / cams["fy"][cid, None, None], torch.ones_like(u)], -1)
        d = torch.einsum("cji,cyxj->cyxi", cams["R"][cid], dc).reshape(-1, 3)          # R^T: camera -> world
        d = d / d.norm(dim=-1, keepdim=True)
        o = cams["C"][cid].repeat_interleave(DM * DM, 0)
        near, far, ok = ray_box(o, d, lo, hi)
        t = near.clone(); depth = torch.full_like(t, float("inf"))
        left = torch.zeros_like(ok)                       # has been in open air
        alive = torch.nonzero(ok).squeeze(1)
        for _ in range(max_iter):
            if len(alive) == 0:
                break
            s = grid_at(G, org, step, o[alive] + d[alive] * t[alive, None])
            air = left[alive] | (s >= 0)
            left[alive] = air
            hit = air & (s < 0)
            depth[alive[hit]] = torch.maximum(t[alive[hit]] + s[hit], near[alive[hit]])   # back off the overshoot
            t[alive] += (0.9 * s.abs()).clamp(min=0.5 * step)
            alive = alive[~hit & (t[alive] < far[alive])]
        if len(alive):
            depth[alive] = t[alive]                       # still grazing a surface: call it a hit
        out[cid] = depth.view(len(cid), DM, DM)
    return out


@torch.no_grad()
def seen_counts(depth, cams, P, margin, chunk=500_000, batch=32):
    """For points P (metres): how many cameras see them, i.e. they lie in front of the first surface along the
    camera's ray by more than `margin` (depth taken as the nearest surface in a 3 x 3 pixel neighbourhood)."""
    dmin = -Fn.max_pool2d(-depth[:, None], 3, 1, 1)[:, 0]
    cnt = torch.zeros(len(P), dtype=torch.int32, device=DEV)
    n = len(cams["C"])
    for k in range(0, len(P), chunk):
        p = P[k:k + chunk]
        for c0 in range(0, n, batch):
            cid = torch.arange(c0, min(n, c0 + batch), device=DEV)
            rel = p[None] - cams["C"][cid, None]
            X = torch.einsum("cij,cnj->cni", cams["R"][cid], rel)
            z = X[..., 2]
            zs = torch.where(z > 0.1, z, torch.ones_like(z))
            iu = torch.floor((cams["fx"][cid, None] * X[..., 0] / zs + cams["cx"][cid, None]) / cams["W"][cid, None] * DM).long()
            iv = torch.floor((cams["fy"][cid, None] * X[..., 1] / zs + cams["cy"][cid, None]) / cams["H"][cid, None] * DM).long()
            ok = (z > 0.1) & (iu >= 0) & (iu < DM) & (iv >= 0) & (iv < DM)
            dd = dmin[cid[:, None], iv.clamp(0, DM - 1), iu.clamp(0, DM - 1)]
            cnt[k:k + chunk] += (ok & (rel.norm(dim=-1) < dd - margin)).sum(0).int()
    return cnt


def grow(mask, within, cells):
    """Geodesic dilation of `mask` by `cells` steps (6-neighbourhood), staying inside `within`."""
    for _ in range(cells):
        g = mask.clone()
        g[1:] |= mask[:-1]; g[:-1] |= mask[1:]; g[:, 1:] |= mask[:, :-1]; g[:, :-1] |= mask[:, 1:]
        g[:, :, 1:] |= mask[:, :, :-1]; g[:, :, :-1] |= mask[:, :, 1:]
        mask = g & within
    return mask


@torch.no_grad()
def unseen_air(G, org, step, cams, k=1, near=3.0, grow_m=0.5, extra_seen=None):
    """Air cells of grid G (metres) that no camera can see: photos show nothing there, so it must be solid (inner
    cavities and tunnels). Air seen by at least k cameras is grown by grow_m metres into the air around it (the depth
    test cannot resolve the thin air layer right in front of a surface); air further than `near` from any surface counts
    as seen; extra_seen: cells known to be seen (sight lines to clicked control points). Returns the bool grid of
    unseen air."""
    empty = G >= 0
    test = empty & (G < near)
    idx = torch.nonzero(test)
    cnt = seen_counts(depth_maps(G, org, step, cams), cams, org + idx.float() * step, 1.5 * step)
    seen = empty & ~test
    seen[idx[:, 0], idx[:, 1], idx[:, 2]] = cnt >= k
    if extra_seen is not None:
        seen |= extra_seen & empty
    seen = grow(seen, empty, int(round(grow_m / step)))
    return empty & ~seen


@torch.no_grad()
def solid_on_lines(G, org, step, A, B, chunk=20_000, max_pts=4_000_000):
    """Length (m) of solid (G < 0) on the segments A -> B, sampled every grid step. At most max_pts samples at a time
    (long lines from far cameras made 20k-line chunks take ~5 GB)."""
    out = torch.zeros(len(A), device=DEV)
    Lall = (B - A).norm(dim=-1).clamp(min=1e-6)
    k = 0
    while k < len(A):
        m = max(1, min(chunk, max_pts // (int(Lall[k:k + chunk].max().item() / step) + 1)))
        a, b, L = A[k:k + m], B[k:k + m], Lall[k:k + m]
        n = int(L.max().item() / step) + 1
        ts = (torch.arange(n, device=DEV, dtype=torch.float32) + 0.5) * step
        P = a[:, None] + ((b - a) / L[:, None])[:, None] * ts[None, :, None]
        s = grid_at(G, org, step, P.reshape(-1, 3)).view(len(a), n)
        out[k:k + m] = ((s < 0) & (ts[None] < L[:, None])).sum(1).float() * step
        k += m
    return out


def cp_air_setup(cps, keys, want, sl_cam, sl_pt, sl_open, C):
    """--cp-air (2026-12-20): the usable sight lines (camera indices) of each listed control point.
    Returns (point index per listed point, start, count, camera indices of all their lines) or None."""
    pidx, starts, counts, cams = [], [], [], []
    for i, k in enumerate(keys):
        if k.split()[-1] not in want:
            continue
        sel = (sl_pt == i) & sl_open[sl_cam]
        n = int(sel.sum())
        if n < 2:
            print(f"--cp-air: point {k.split()[-1]} has {n} usable sight lines, left out", flush=True)
            continue
        cc = sl_cam[sel]
        D = C[cc] - cps[i]; D = D / D.norm(dim=1, keepdim=True)
        u = D.mean(0); un = u / u.norm()
        spread = float(torch.rad2deg(torch.acos((D @ un).clamp(-1, 1))).mean())
        print(f"--cp-air: point {k.split()[-1]}: {n} sight lines, toward the cameras ({un[0]:+.2f}, {un[1]:+.2f}, {un[2]:+.2f}), "
              f"spread {spread:.0f} deg", flush=True)
        pidx.append(i); starts.append(len(cams)); counts.append(n); cams += cc.tolist()
    if not pidx:
        return None
    dev = cps.device
    return (torch.tensor(pidx, device=dev), torch.tensor(starts, device=dev), torch.tensor(counts, device=dev),
            torch.tensor(cams, device=dev))


def cp_air_loss(model, base, C, air, n, margin, length, slope):
    """--cp-air: along the sight lines of the listed control points, from `margin` to `length` m before the point, the field
    must be at least slope * t (air; slope 0.2 holds for lines down to ~12 deg off the surface). A near-zero 'fog' wall in
    front of a point otherwise stays, with the point kept as a small dent (79/80 in run28: mesh 35 cm off).
    Points are drawn evenly per listed point, then a random line of it. Metres."""
    pidx, starts, counts, cams = air
    dev = cams.device
    with torch.no_grad():
        j = torch.randint(len(pidx), (n,), device=dev)
        k = starts[j] + torch.minimum((torch.rand(n, device=dev) * counts[j]).long(), counts[j] - 1)
        X = base[pidx[j]]; d = X - C[cams[k]]; d = d / d.norm(dim=1, keepdim=True)
        t = margin + torch.rand(n, device=dev) * (length - margin)
        P = X - d * t[:, None]
    s = model.sdf((P - CENTER.to(dev)) / SCALE) * SCALE
    return Fn.relu(slope * t - s).mean()


def bend_cm(model):
    """Mirror plane offset in cm at x = 5, 50 and 95 m."""
    x = (torch.tensor([5.0, 50.0, 95.0]) - CENTER[0]) / SCALE
    b = model.bend.detach().cpu()
    return "/".join(f"{v:+.1f}" for v in ((b[0] + b[1] * x + b[2] * x * x) * SCALE * 100).tolist())


def flat_patch(points, ids, shrink=0.5):
    """A flat, clear deck given by control points: plane z = a + b x (no roll, the model is mirror-symmetric) and the
    convex outline of the points and their mirror images, shrunk by `shrink` metres. Returns (a, b, outline ccw)."""
    H = np.array([points[f"point {i}"] for i in ids if f"point {i}" in points])
    A = np.c_[np.ones(len(H)), H[:, 0]]
    a, b = np.linalg.lstsq(A, H[:, 2], rcond=None)[0]
    q = np.r_[H[:, :2], H[:, :2] * [1, -1]]
    q = q[np.lexsort((q[:, 1], q[:, 0]))]
    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    outline = np.array(half(q)[:-1] + half(q[::-1])[:-1])
    res = H[:, 2] - (a + b * H[:, 0])
    print(f"flat deck from {len(H)} control points: z = {a:.3f} + {b:.5f} x, residual RMS {np.sqrt((res ** 2).mean()) * 100:.1f} cm", flush=True)
    return a, b, outline, shrink


def sample_flat(patch, n):
    a, b, outline, shrink = patch
    lo, hi = outline.min(0), outline.max(0)
    xy = torch.rand(n * 3, 2, device=DEV) * torch.tensor(hi - lo, dtype=torch.float32, device=DEV) + torch.tensor(lo, dtype=torch.float32, device=DEV)
    ok = torch.ones(len(xy), dtype=torch.bool, device=DEV)
    for k in range(len(outline)):
        p0, p1 = outline[k], outline[(k + 1) % len(outline)]
        e = p1 - p0
        nrm = np.array([-e[1], e[0]]) / np.linalg.norm(e)                    # inward for a ccw outline
        ok &= ((xy[:, 0] - float(p0[0])) * float(nrm[0]) + (xy[:, 1] - float(p0[1])) * float(nrm[1])) > shrink
    xy = xy[ok][:n]
    P = torch.stack([xy[:, 0], xy[:, 1], a + b * xy[:, 0]], -1)
    nz = torch.tensor([-b, 0.0, 1.0], dtype=torch.float32, device=DEV)
    return P, nz / nz.norm()


CP_OVERRIDE = None     # --cp-override: {"point N": xyz (BA m)} replacing or adding control points of ba-points.csv


def read_ba_points(ba):
    import csv
    pts = {r["point"]: np.array([float(r[k]) for k in "xyz"]) for r in csv.DictReader(open(Path(ba) / "ba-points.csv", encoding="utf-8"))
           if all(r[k] not in ("", "nan") for k in "xyz")}
    if CP_OVERRIDE:
        pts.update({k: np.array(v, dtype=float) for k, v in CP_OVERRIDE.items()})
    return pts


UP_BASE = 64           # --up-base: sharpness of the first round of extra places along a ray (normalized units), doubled every round
MASKS = None           # --mask-dir: folder with ship masks that end at the ship's edge; 160 = unknown
MASK_OFF = 77          # mask value of pixels that may show the background through the ship: no outline and no colour from them
THROUGH = None         # --through: dict(file=npz of tools_ship_through.py, held=[beginnings of photo names kept for the check])
CAM_OVERRIDE = None    # --cam-override: {photo name: {R, t (world->camera, BA), fx, fy, cx, cy (full-res px), tex_exclude}}


def read_cams(ba):
    """read_cameras with the --cam-override poses put in (photos the BA placed wrongly, e.g. on-deck photos solved as
    telephoto; work-rs-data2/shipsdf/cam_override_ondeck.py)."""
    cams = read_cameras(ba)
    for c in cams:
        e = (CAM_OVERRIDE or {}).get(c["name"])
        if e:
            c.update(R=np.array(e["R"], dtype=np.float64), t=np.array(e["t"], dtype=np.float64),
                     fx=float(e["fx"]), fy=float(e["fy"]), cx=float(e["cx"]), cy=float(e["cy"]))
    return cams


def load_cp_override(path):
    """CSV with point,x,y,z columns (BA m), e.g. work-rs-data2/shipsdf/cp_overrides_20261219.csv (point 57 split into 57 and 87)."""
    import csv
    return {r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open(path, encoding="utf-8"))}


def deck_ray_weights(r, ro, rd, ids, data, w_mine, w_other, up=0.8):
    """Colour-loss weight of each rendered ray (--deck-photos). A ray whose surface hit is an up-facing face (normal z > up)
    inside a deck zone counts 1 + w_mine x steepness when its photo is marked for that deck (steepness 0 at 14 degrees from
    the deck plane, 1 from 37 degrees on), w_other when it is not; all other rays 1. Returns weights, deck hits, marked hits."""
    w = r["weights"].detach(); B, S = w.shape
    op = w.sum(1)
    P = (ro + rd * (r["depth"].detach() / op.clamp(min=1e-6))[:, None]) * SCALE + CENTER.to(DEV)
    g = (w[..., None] * r["grad"].detach().view(B, S, 3)).sum(1)
    n = g / (g.norm(dim=-1, keepdim=True) + 1e-9)
    Zb = data.zone_box
    inz = ((P[:, None, 0] >= Zb[None, :, 0]) & (P[:, None, 0] <= Zb[None, :, 1]) & (P[:, None, 1].abs() <= Zb[None, :, 2])
           & (P[:, None, 2] >= Zb[None, :, 3]) & (P[:, None, 2] <= Zb[None, :, 4]))                     # rays x zones
    deck = inz.any(1) & (n[:, 2] > up) & (op > 0.5)
    mine = deck & (inz & data.deck_of[ids]).any(1)
    steep = (((rd * n).sum(-1).abs() - 0.25) / 0.35).clamp(0, 1)
    wt = torch.ones(B, device=DEV)
    wt = torch.where(mine, 1 + w_mine * steep, wt)
    wt = torch.where(deck & ~mine, torch.full_like(wt, w_other), wt)
    return wt, deck, mine


def train(o):
    torch.manual_seed(0)
    if o.gpu_frac > 0:        # other programs share the card: past its memory Windows pages to system RAM (10-20x slower)
        torch.cuda.set_per_process_memory_fraction(o.gpu_frac)
    out = Path(o.out); out.mkdir(parents=True, exist_ok=True)
    box_lo, box_hi = [0.0, -13.0, o.zmin], [104.0, 13.0, 40.0]
    trust = None
    if o.trust:
        trust = {l.split("\t")[0]: float(l.split("\t")[1]) for l in open(o.trust, encoding="utf-8") if "\t" in l}
    erode, etag = None, ""
    global MASKS, UP_BASE
    MASKS, UP_BASE = o.mask_dir or None, o.up_base
    if MASKS:
        etag = "_" + MASKS; print(f"ship masks from {MASKS} (they end at the ship's edge: not shrunk)", flush=True)
    elif o.mask_erode > 0 or o.mask_erode_file:
        per = {}
        if o.mask_erode_file:     # name<TAB>offset (px, < 0: mask bigger than the photo's edge) from scratchpad mask_edge2.py
            for l in open(o.mask_erode_file, encoding="utf-8"):
                f_ = l.rstrip("\n").split("\t")
                if len(f_) >= 2:
                    per[f_[0]] = float(np.clip(-float(f_[1]), 0.0, 6.0))
        erode = (o.mask_erode, per)
        etag = f"_e{o.mask_erode:g}" + (f"_{Path(o.mask_erode_file).stem}" if o.mask_erode_file else "")
        print(f"masks shrunk: {len(per)} photos by their measured growth (median {np.median(list(per.values())) if per else 0:.1f} px), "
              f"others by {o.mask_erode:g} px", flush=True)
    data = Data(o.ba, o.max_side, o.holdout, box_lo, box_hi, cache=out.parent / f"cache_{int(o.max_side)}_z{o.zmin:g}{etag}.pt", trust=trust,
                erode=erode)
    deck_on = bool(o.deck_photos)
    if deck_on:          # deck photos marked by the user: extra rays on their decks, steep views of the deck count more
        dph = {}
        for l in open(o.deck_photos, encoding="utf-8"):
            f_ = l.rstrip("\n").split("\t")
            if len(f_) >= 2 and not l.startswith("#"):
                dph[f_[0]] = [z for z in f_[1].split(",") if z]
        zones = json.load(open(o.deck_zones, encoding="utf-8"))
        n_pairs = data.set_deck(dph, zones)
        n_mark = data.deck_of.any(1)
        print(f"deck photos {o.deck_photos}: {int(n_mark.sum())} of {len(dph)} in this run ("
              + ", ".join(f"{z} {int(data.deck_of[:, j].sum())}" for j, z in enumerate(data.zone_names))
              + f"), {int((n_mark & ~data.hold & ~data.drop).sum())} train; {n_pairs} photo/deck pairs for {o.deck_rays} extra rays "
              f"per step; deck hits count 1 + {o.w_deck_photo:g} x steepness (marked photos) or {o.w_deck_other:g} (others) "
              f"from step {o.deck_start}", flush=True)
    if o.zone_rays > 0:  # extra rays on the detailed areas, from the full-size photos (tools_shipsdf_zones.py)
        assert o.zone_pool, "--zone-rays needs --zone-pool"
        print("detailed areas {}: {} photos, {} groups, {} full-size pixels; ".format(o.zone_pool, *data.set_zone_pool(o.zone_pool))
              + f"{o.zone_rays} extra rays per step, weight {o.w_zone:g}", flush=True)
    model = ShipSDF(len(data.meta), box_lo, box_hi).to(DEV)
    if o.mirror_eps > 0:
        model.set_mirror_eps(o.mirror_eps)
        print(f"smooth mirror: |y| -> sqrt(y^2 + {o.mirror_eps:g}^2) - {o.mirror_eps:g} (m)", flush=True)
    # plane directions (--axes, --w-axis): where the user's model has a flat face nearby (wall, deck, wheelhouse facet;
    # um_axes.py groups its faces into plane families), our surface normals within --axis-cone of that face's direction
    # are pulled onto it. Directions only: the user's model is often off in position (helideck 0.8 m low)
    ax_lab = None
    if o.axes and o.w_axis > 0:
        az = np.load(o.axes)
        ax_lab = torch.as_tensor(az["lab"], device=DEV)                       # (nx, ny, nz) int8: 0/1/2 axis, -1 none
        ax_org = torch.as_tensor(az["org"], dtype=torch.float32, device=DEV)
        ax_step = float(az["step"])
        ax_dir = torch.as_tensor(az["dirs"], dtype=torch.float32, device=DEV)  # rows: the ship's x, y, z axes in BA
        ax_n = torch.tensor(ax_lab.shape, device=DEV)
        ax_c0, ax_c1 = [float(v) for v in o.axis_cone.split(",")]
        print(f"plane directions {o.axes}: {len(ax_dir)} families, {int((ax_lab >= 0).sum()) * ax_step ** 3:.0f} m3 labelled, "
              f"cone {ax_c0:g}-{ax_c1:g} deg", flush=True)

        def axis_at(X):
            i = torch.round((X - ax_org) / ax_step).long()
            ok = ((i >= 0) & (i < ax_n)).all(-1)
            i = torch.where(ok[:, None], i, torch.zeros_like(i))
            lab = ax_lab[i[:, 0], i[:, 1], i[:, 2]].long()
            return torch.where(ok, lab, torch.full_like(lab, -1))
    cam_open = cam_board = None
    if o.prior:
        pz = np.load(o.prior)
        model.set_prior(pz["grid"], pz["org"], float(pz["step"]), pz["air"] if "air" in pz.files else None)
        with torch.no_grad():
            pc = model.prior_sdf((data.C - CENTER.to(DEV)) / SCALE) * SCALE
            # standing on a deck: prior solid 0.5 - 2.6 m below the camera (a person holding it), not inside the prior
            below = torch.stack([model.prior_sdf((data.C - torch.tensor([0.0, 0.0, dz], device=DEV) - CENTER.to(DEV)) / SCALE)
                                 for dz in np.arange(0.5, 2.65, 0.1)], 1)
        cam_open = pc > 0.3            # outside the prior: the camera is in open air
        cam_board = cam_open & (below < 0).any(1)
        if o.drop_tie_scenes:          # video scenes with a wrong camera path: normal rules
            bad = torch.tensor([m["name"].startswith(tuple(o.drop_tie_scenes.split(","))) for m in data.meta], device=DEV)
            cam_board &= ~bad
        print(f"prior {o.prior}: {float((model.prior_grid < 0).sum()) * float(model.prior_step) ** 3:.0f} m3 solid; "
              f"{int(cam_board.sum())} cameras standing on deck, {int((pc <= 0.3).sum())} inside the prior: "
              + ", ".join(sorted(set(m["name"].rsplit("_", 1)[0][:24] for m, b in zip(data.meta, cam_board.tolist()) if b))), flush=True)
    if hasattr(model, "prior_grid"):     # sampling box of the prior tracking: the prior grid
        trk_lo = model.prior_org
        trk_hi = model.prior_org + (torch.tensor(model.prior_grid.shape, device=DEV).flip(0) - 1).float() * model.prior_step
    air_pts = air_use = None; air_first = True
    if hasattr(model, "prior_air") and o.w_deckair > 0:
        a_ = model.prior_air > 0
        if o.air_erode > 0:          # 25 Dec 2026: the open space often reaches one cell into real walls (6.7 % of the held-back points on flat plating lay in it): only cells open all round count
            a_ = Fn.max_pool3d((~a_).to(torch.float16 if a_.is_cuda else torch.float32)[None, None], 2 * o.air_erode + 1, stride=1, padding=o.air_erode)[0, 0] == 0
        ia = torch.nonzero(a_); del a_                                   # (z, y, x) indices
        air_pts = model.prior_org + ia.flip(1).float() * model.prior_step
        del ia
        print(f"deck air: {len(air_pts) * float(model.prior_step) ** 3:.0f} m3 must stay empty", flush=True)
    tP, tsig, op, oc = load_ties(o.ba, [m["name"] for m in data.meta], box_lo, box_hi,
                                 drop_scenes=tuple(o.drop_tie_scenes.split(",")) if o.drop_tie_scenes else ())
    fix = None
    if o.sym_fix:
        fix = np.load(o.sym_fix)
        tP0 = tP; tP = sym_fix_y(tP, fix)
        mv = np.abs(tP[:, 1] - tP0[:, 1])
        print(f"--sym-fix {o.sym_fix}: {int((mv > 0.01).sum())} ties moved sideways (max {mv.max() * 100:.1f} cm)", flush=True)
    ties = torch.tensor(tP, dtype=torch.float32, device=DEV)
    tie_sig = torch.tensor(tsig, dtype=torch.float32, device=DEV)
    tie_eff = o.tie_floor + o.tie_gain * tie_sig          # real scatter of BA12 ties: about 0.14 m + 0.9 x the estimate
    tie_w = (0.1 / tie_eff).pow(2).clamp(max=1.0)         # full weight for ties known to 10 cm or better
    pull_P, pull_w, pull_c, pull_e = ties, tie_w, None, None # the points that pull the surface: the BA's ties, or --ties-npz
    if o.ties_npz:
        tz = np.load(o.ties_npz); pe = torch.tensor(tz["eff"], dtype=torch.float32, device=DEV)
        pull_P = torch.tensor(tz["X"], dtype=torch.float32, device=DEV)
        pull_w = (o.tie_ref / pe).pow(2).clamp(max=1.0); pull_c = 2.5 * pe     # weight and outlier scale from each point's own error
        pull_e = pe if o.tie_dead > 0 else None
        print(f"surface points {o.ties_npz}: {len(pull_P)}, good to {pe.median() * 100:.1f} cm (median), {int((np.abs(tz['n']).sum(1) > 0).sum())} "
              f"of them smoothed over the flat patch around them; the BA's ties only give lines of sight", flush=True)
    keep = ~data.hold[torch.tensor(oc, device=DEV)] & ~data.drop[torch.tensor(oc, device=DEV)]   # training photos only
    obs_p = torch.tensor(op, device=DEV)[keep]; obs_c = torch.tensor(oc, device=DEV)[keep]
    cpd = {k: v for k, v in read_ba_points(o.ba).items() if k.split()[-1] not in set((o.cp_exclude or "").split(","))}
    if fix is not None:        # control points without a mirror partner (pairs were held symmetric in the BA) get the same fix
        allp = np.array(list(cpd.values()))
        moved = []
        for k, v in list(cpd.items()):
            paired = np.any((np.abs(allp[:, 0] - v[0]) < 0.3) & (np.abs(allp[:, 2] - v[2]) < 0.3) & (np.abs(allp[:, 1] + v[1]) < 0.1) & (np.abs(v[1]) > 0.2))
            if not paired:
                nv = sym_fix_y(v[None], fix)[0]
                if abs(nv[1] - v[1]) > 0.005:
                    moved.append(f"{k.split()[-1]} {100 * (nv[1] - v[1]):+.0f}"); cpd[k] = nv
        print(f"--sym-fix control points moved (cm): {', '.join(moved) or 'none'}", flush=True)
    if o.sym_zone:
        model.set_sym_zone([float(v) for v in o.sym_zone.split(",")])
        print(f"--sym-zone {o.sym_zone}: no asymmetric correction in x {model.szone[0]}-{model.szone[1]}, z {model.szone[2]}-{model.szone[3]}, |y| > {model.szone[4]}", flush=True)
    cps = torch.tensor(np.array(list(cpd.values())), dtype=torch.float32, device=DEV) if o.points else None
    if o.points and o.cp_exclude:
        print(f"control points left out: {o.cp_exclude}", flush=True)
    cpx = None
    if o.points_extra and o.w_cpx > 0:     # automatic points (tools_auto_points.py): measured in the BA frame, no mirror bend
        import csv
        rows = list(csv.DictReader(open(o.points_extra, encoding="utf-8")))
        if o.extra_holdout:              # keep every k-th point out of training, to check the result against
            rows = [r for r in rows if int(r["point"].split()[-1]) % o.extra_holdout != 0]
        cpx = torch.tensor([[float(r[k]) for k in "xyz"] for r in rows], dtype=torch.float32, device=DEV)
        cpx_rows = rows
        print(f"{len(cpx)} automatic control points from {o.points_extra} (weight {o.w_cpx})", flush=True)
    # lines of sight to the control points (user clicks) and automatic points (their photos): empty up to just before the
    # point. Without this a wall that sits too far out keeps the point as a small dent (SDF zero at the point only).
    sl_cam = sl_pt = sl_open = None
    if o.w_cpfree > 0:
        import ntpath
        idx = {m["name"]: i for i, m in enumerate(data.meta)}
        A_, B_ = [], []
        if o.points and cps is not None:
            pos = {k: i for i, k in enumerate(cpd.keys())}
            for line in open(o.cp_clicks, encoding="utf-8"):
                f_ = line.strip().split(",")
                if len(f_) >= 4 and ntpath.basename(f_[0]) in idx and f_[1] in pos:
                    A_.append(idx[ntpath.basename(f_[0])]); B_.append(pos[f_[1]])
        n_cp_lines = len(A_)
        if cpx is not None:
            off = len(cps) if (o.points and cps is not None) else 0
            for j, r in enumerate(cpx_rows):
                for ob in (r.get("obs") or "").split(";"):
                    if ob.split("@")[0] in idx:
                        A_.append(idx[ob.split("@")[0]]); B_.append(off + j)
        if A_:
            sl_cam = torch.tensor(A_, device=DEV); sl_pt = torch.tensor(B_, device=DEV)
            sl_open = ~data.drop if cam_open is None else (cam_open & ~data.drop)
            print(f"lines of sight: {n_cp_lines} to control points, {len(A_) - n_cp_lines} to automatic points "
                  f"({int(sl_open[sl_cam].sum())} from usable cameras), weight {o.w_cpfree}", flush=True)
    # --cp-solid: listed control points sit on the outside of a solid body (e.g. the stern bumper edge, user 2026-12-19).
    # The control-point term alone can be met by the field just touching zero there (no surface; the mesh stays ~40 cm
    # inside at 3/7 in every run). Here the segment from the point inward to the nearest solid of the prior must be solid.
    cps_solid = None
    if o.cp_solid and cps is not None:
        assert hasattr(model, "prior_grid"), "--cp-solid needs --prior"
        want = set(o.cp_solid.split(","))
        g1 = torch.arange(-15, 16, device=DEV, dtype=torch.float32) * 0.1
        offs = torch.stack(torch.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3)
        rows = []
        for i, k in enumerate(cpd.keys()):
            if k.split()[-1] not in want:
                continue
            with torch.no_grad():
                q = cps[i] + offs
                sol = (model.prior_sdf((q - CENTER.to(DEV)) / SCALE) * SCALE) < 0
            if not sol.any():
                print(f"--cp-solid: point {k.split()[-1]} has no prior solid within 1.5 m, left out", flush=True)
                continue
            d = offs[sol].norm(dim=1); j = int(d.argmin())
            rows.append((i, (offs[sol][j] / d[j]).tolist(), float(d[j])))
            print(f"--cp-solid: point {k.split()[-1]} solid inward {d[j]:.2f} m along "
                  f"({rows[-1][1][0]:+.2f}, {rows[-1][1][1]:+.2f}, {rows[-1][1][2]:+.2f})", flush=True)
        if rows:
            cps_solid = (torch.tensor([r[0] for r in rows], device=DEV), torch.tensor([r[1] for r in rows], device=DEV),
                         torch.tensor([r[2] for r in rows], device=DEV))
    cps_air = None
    if o.cp_air and cps is not None:
        assert sl_cam is not None, "--cp-air needs the sight lines (--w-cpfree > 0 and --cp-clicks)"
        cps_air = cp_air_setup(cps, list(cpd.keys()), set(o.cp_air.split(",")), sl_cam, sl_pt, sl_open, data.C)
    print(f"{len(ties)} tie points (depth sigma median {tie_sig.median() * 100:.0f} cm, {int((tie_sig <= 0.1).sum())} within 10 cm), "
          f"{len(obs_p)} free-space rays" + (f", {len(cps)} control points" if cps is not None else ""), flush=True)
    blo, bhi = torch.tensor(box_lo, device=DEV), torch.tensor(box_hi, device=DEV)
    patches = [flat_patch(read_ba_points(o.ba), [int(v) for v in g.split(",")]) for g in (o.flat or [])]
    it0 = 0
    if o.init:                         # go on from an earlier run with the same photos
        ck0 = torch.load(o.init, map_location=DEV, weights_only=False)
        assert ck0["names"] == [m["name"] for m in data.meta], "--init: that run had other photos"
        old = {k: v for k, v in ck0["model"].items() if not k.startswith("prior_")}          # the solid core comes from --prior
        keep_ = {k: getattr(model, k) for k in ("prior_grid", "prior_air", "prior_org", "prior_step") if hasattr(model, k)}
        model.load_state_dict({**old, **keep_})
        it0 = o.start_at
        print(f"goes on from {o.init} (step {ck0['iteration']}{', averaged weights' if ck0.get('averaged') else ''}) at step {it0}; "
              f"learning rate {o.lr_scale:g} x, falling to a tenth of that at step {o.iters}", flush=True)
        if o.dist_map:
            a_, b_ = (float(v) for v in o.dist_map.split(",")); model.dist_map.copy_(torch.tensor([a_ / SCALE, b_ / SCALE], device=DEV)); model.dmap = (a_ / SCALE, b_ / SCALE)
            print(f"distances stretched: {1 + a_ / b_:.1f} x at the surface, + {a_ * 100:.0f} cm far from it (the surface itself does not move)", flush=True)
        del ck0, old
    if o.sides:
        zones = [tuple(float(v) for v in z.split(",")) for z in o.sides.split(";")]
        if o.init and model.grid_s is not None and len(model.side_zones):
            model.more_sides(zones)                       # the run it goes on from has its own sides already: keep them
        else:
            model.own_sides(zones)
        print("port and starboard have their own fine detail in " + "; ".join(f"x {a:g}-{b:g}, z {c:g}-{d:g}" for a, b, c, d in zones), flush=True)
    if o.grow_geo or o.grow_col:
        model.grow(o.grow_geo, o.grow_col)
    grids = [model.grid.emb, model.cgrid.emb] + ([model.grid_s.emb] if model.grid_s is not None else [])
    nets = [p for n, p in model.named_parameters() if not n.endswith(".emb") and not n.startswith("h.") and n not in ("variance", "bend", "cam_rot")]
    opt = torch.optim.Adam([dict(params=grids, lr=1e-2), dict(params=nets, lr=1e-3), dict(params=[model.variance], lr=1e-3),
                            dict(params=[model.bend], lr=o.lr_bend if o.bend else 0.0),
                            dict(params=[model.agrid.emb], lr=1e-2), dict(params=list(model.h.parameters()), lr=1e-3),
                            dict(params=[model.cam_rot], lr=o.lr_pose if o.pose else 0.0)],
                           betas=(0.9, 0.99), eps=1e-15, fused=True if o.lean and DEV == "cuda" else None)
    base_lr = [g["lr"] for g in opt.param_groups]
    lo, hi = model.lo, model.hi
    log = open(out / "train.log", "a", encoding="utf-8")
    solid_pts, ema = None, None
    # line of sight (--w-vis): cameras of the training photos; free-space lines as segments inside the box
    vcams = vis_cams(data.Rw[data.train_ids], data.C[data.train_ids], data.fx[data.train_ids], data.fy[data.train_ids],
                     data.cx[data.train_ids], data.cy[data.train_ids], data.W[data.train_ids], data.H[data.train_ids])
    unseen_pts, free_idx = None, torch.arange(len(obs_p), device=DEV)
    with torch.no_grad():
        fX, fC = ties[obs_p], data.C[obs_c]
        fdist = (fX - fC).norm(dim=-1); fdn = (fX - fC) / fdist[:, None]
        fnear, _, _ = ray_box(fC, fdn, blo, bhi)
        fend = fdist - (0.3 + 2 * tie_sig[obs_p])
        fA, fB = fC + fdn * fnear[:, None], fC + fdn * fend.clamp(min=0)[:, None]
        fseg = fend > fnear + 0.1
    ema_it = int(o.ema_start * o.iters) if o.ema_start < 1 else o.iters + 1
    sharp = [float(v) for v in o.s_floor.split(",")] if o.s_floor else None
    if sharp:         # left to itself the learned sharpness stays at ~7 per metre: every surface is drawn as a haze ~30 cm thick, gaps of that size vanish
        print(f"surface sharpness at least {sharp[0]:g} per metre, rising to {sharp[1]:g} at 80 % of the run (learned so far: {model.inv_s().item() / SCALE:.1f})", flush=True)
    gpool = gseen = None; n_like = []
    if o.w_ncc > 0:
        t_ = time.time(); gpool = GreyPool(o.ba, data, box_lo, box_hi, cache=Path(o.ncc_cache) if o.ncc_cache else None); gseen = SeenFrom(blo, bhi, o.ncc_grid)
        print(f"patches between photos: {len(gpool.pix) / 1e6:.0f} million full-size pixels in grey ({time.time() - t_:.0f} s); weight {o.w_ncc:g} from step {it0 + o.ncc_start}", flush=True)
    sight = Sight(o.sight_npz, data, blo, bhi, o.sight_margin, o.sight_graze) if o.sight_npz else None
    tight = None
    if o.air_points and air_pts is not None:
        tz = np.load(o.ties_npz); tight = Tight(torch.tensor(tz["X"][tz["eff"] <= o.air_points], dtype=torch.float32, device=DEV)); print(f"open space: {len(tight.P)} points good to {100 * o.air_points:g} cm have the last word", flush=True)
    chk_P = tpatch = None
    if o.ties_npz:
        tz = np.load(o.ties_npz); q_ = tz["X"][tz["eff"] <= 0.0451]
        if o.w_tie_patch > 0:      # patches of --tie-patch metres with at least 4 tight points: where each one's points start in the sorted list, and how many there are
            g_ = np.floor(q_ / o.tie_patch).astype(np.int64); g_ -= g_.min(0); g_ = (g_[:, 0] * 100003 + g_[:, 1]) * 100003 + g_[:, 2]; k_ = np.argsort(g_, kind="stable"); st_ = np.flatnonzero(np.r_[True, np.diff(g_[k_]) != 0]); n_ = np.diff(np.r_[st_, len(k_)]); ok_ = n_ >= 4
            tpatch = (torch.tensor(q_[k_], dtype=torch.float32, device=DEV), torch.tensor(st_[ok_], device=DEV), torch.tensor(n_[ok_], device=DEV)); print(f"{ok_.sum()} patches of {o.tie_patch:g} m hold {n_[ok_].sum()} tight points (median {np.median(n_[ok_]):.0f}); the surface has to pass through the middle of each patch's points", flush=True)
        chk_P = torch.tensor(q_[np.random.default_rng(0).permutation(len(q_))[:40000]], dtype=torch.float32, device=DEV) if len(q_) > 1000 else None

    def depth_():
        """how deep the surface lies behind the tightest checked points (median, cm) and how far from them (median, cm)"""
        with torch.no_grad(): d_ = torch.cat([model.sdf((a - CENTER.to(DEV)) / SCALE) * SCALE for a in chk_P.split(20000)]) * 100
        return f"depth {d_.median().item():+.1f} cm, off {d_.abs().median().item():.1f}  "
    smooth_r = [float(v) for v in o.smooth_r.split(",")] if o.smooth_robust > 0 else None
    if o.pose_zero:
        with torch.no_grad(): model.cam_rot.zero_()
        print("photo rotations learned by earlier runs set back to zero (the cameras of the solve fit the matched points better)", flush=True)
    half = o.iters // 2
    print(f"tie weight mean {tie_w.mean():.2f}; tie pull fades to {o.tie_fade:g} after step {half}; "
          f"weights averaged from step {ema_it}" + (f"; mirror plane may bend from step {o.bend_start}" if o.bend else ""), flush=True)
    t0 = time.time()
    for it in range(it0 + 1, (o.stop_at or o.iters) + 1):
        f = min(1.0, (it - it0) / 300) * 0.1 ** ((it - it0) / (o.iters - it0)) * o.lr_scale
        for g, b in zip(opt.param_groups, base_lr):
            g["lr"] = b * f
        opt.param_groups[3]["lr"] = base_lr[3] * f * (it >= o.bend_start)   # the mirror plane may bend once the shape exists
        ramp = lambda start: min(1.0, max(0.0, (it - start + 1) / o.ramp))     # new parts start gently: Adam's first steps
        for k in (4, 5):                                                       # are full size and would jolt the surface
            opt.param_groups[k]["lr"] = base_lr[k] * f * ramp(o.asym_start)
        opt.param_groups[6]["lr"] = base_lr[6] * f * ramp(o.pose_start) if o.pose else 0.0
        model.grid.n_active = min(model.grid.L, 5 + it // o.level_every)
        if model.grid_s is not None:
            model.grid_s.n_active = model.grid.n_active
        model.asym_on = it >= o.asym_start            # symmetric shape first, asymmetric correction later
        cos_anneal = min(1.0, it / 4000)
        if sharp:
            model.s_floor = sharp[0] * (sharp[1] / sharp[0]) ** min(1.0, (it - it0) / (0.8 * (o.iters - it0))) * SCALE
        ro, rd, rgb, m, ids = data.sample(o.images, o.rays)
        off_ = torch.round(m * 255) == MASK_OFF if THROUGH or MASKS else torch.zeros_like(m, dtype=torch.bool); n_out = len(ids)
        if THROUGH and o.through_rays > 0:    # lines of sight right through the ship: they must meet nothing
            ro, rd, rgb, m, ids = (torch.cat([a, b]) for a, b in zip((ro, rd, rgb, m, ids), data.sample_through(o.through_rays)))
            off_ = torch.cat([off_, torch.zeros(o.through_rays, dtype=torch.bool, device=DEV)])
        n_main = len(ids)
        deck_now = deck_on and it >= o.deck_start
        if deck_now and o.deck_rays > 0:      # extra rays on the decks of the marked photos (colour loss only)
            ex = data.sample_deck(o.deck_rays)
            if ex is not None:
                ro, rd, rgb, m, ids = (torch.cat([a, b]) for a, b in zip((ro, rd, rgb, m, ids), ex))
        if o.zone_rays > 0:                   # extra rays on the detailed areas (colour loss only)
            ro, rd, rgb, m, ids = (torch.cat([a, b]) for a, b in zip((ro, rd, rgb, m, ids), data.sample_zones(o.zone_rays)))
        rd0 = rd
        if o.pose and it >= o.pose_start:     # small per-photo rotation of the rays (camera centre fixed)
            wrot = o.pose_max * torch.tanh(model.cam_rot[ids])
            rd = rd + torch.cross(wrot, rd, dim=-1)
            rd = rd / rd.norm(dim=-1, keepdim=True)
        r = render(model, ro, rd, ids, n_coarse=o.coarse, n_up=o.up, steps=o.up_steps, cos_anneal=cos_anneal)
        hit = r["hit"]
        extra = (torch.arange(len(ids), device=DEV) >= n_main)[hit]; thr = ((torch.arange(len(ids), device=DEV) >= n_out)[hit]) & ~extra
        off_ = torch.cat([off_, torch.zeros(len(ids) - len(off_), dtype=torch.bool, device=DEV)])[hit]
        rgb, m, ids = rgb[hit], m[hit], ids[hit]
        inside = m >= 0.5
        err_rgb = torch.sqrt((r["rgb"] - rgb) ** 2 + 1e-4).sum(-1)
        if deck_now:
            with torch.no_grad():
                f_ = ramp(o.deck_start)
                w_deck, d_hit, d_mine = deck_ray_weights(r, ro[hit], rd[hit], ids, data, o.w_deck_photo * f_,
                                                         1.0 - (1.0 - o.w_deck_other) * f_, o.deck_up)
            l_rgb = (err_rgb * inside * w_deck).sum() / (inside & ~extra).sum().clamp(min=1)   # same scale as without
        elif o.zone_rays > 0:                 # a ray of the detailed areas counts --w-zone times an ordinary one
            l_rgb = (err_rgb * inside * torch.where(extra, o.w_zone, 1.0)).sum() / (inside & ~extra).sum().clamp(min=1)
        else:
            l_rgb = (err_rgb * inside).sum() / inside.sum().clamp(min=1)
        mc = (data.maskcam[ids] | thr) & ~extra & ~off_
        op = r["opacity"].clamp(1e-3, 1 - 1e-3)
        l_mask = (Fn.binary_cross_entropy(op, m, reduction="none") * mc).sum() / mc.sum().clamp(min=1)
        l_eik = ((r["grad"].norm(dim=-1) - 1) ** 2).mean()
        l_ncc = torch.zeros((), device=DEV)   # small patches around the rays' surface places must look alike in the other photos
        if gpool is not None and it - it0 >= o.ncc_start:
            if gseen.g is None or (it - it0) % o.ncc_every == 0:
                gseen.refresh(model)
            use_ = inside & ~thr & ~off_
            l_ncc, inf_ = patch_loss(model, data, gpool, gseen, r, ro[hit], rd[hit], rd0[hit], ids, use_, wrot=o.pose_max * torch.tanh(model.cam_rot.detach()) if o.pose and it >= o.pose_start else None, best=o.ncc_best, wide=o.ncc_wide)
            n_like.append((inf_["ncc"], inf_["n"]) if inf_ else (0.0, 0)); l_ncc = l_ncc * min(1.0, (it - it0 - o.ncc_start + 1) / o.ncc_ramp)
        l_asym = r["h"].abs().mean() * SCALE                                  # metres
        # carving: points that enough photos put outside the ship mask must be outside the ship. Candidates: random
        # points in the box, and points that carry weight on the rendered rays (floaters in front of the surface)
        with torch.no_grad():
            Pc = torch.rand(o.carve, 3, device=DEV) * (bhi - blo) + blo
            cand = r["pts"][r["weights"].reshape(-1) > 0.02]
            if len(cand) > o.carve_rays:
                cand = cand[torch.randperm(len(cand), device=DEV)[:o.carve_rays]]
            Pc = torch.cat([Pc, cand * SCALE + CENTER.to(DEV)])
            nvis, nout = data.carve_votes(Pc)
            out_pts = (nout >= 3) & (nout >= o.carve_frac * nvis)   # wrong cameras / mask holes give ~10 % false votes
        l_carve = torch.zeros((), device=DEV)
        if out_pts.any():
            sc, _, _, gc = model.sdf_grad((Pc[out_pts] - CENTER.to(DEV)) / SCALE)
            l_carve = Fn.relu(0.02 - sc * SCALE).mean()                       # metres
            l_eik = l_eik + ((gc.norm(dim=-1) - 1) ** 2).mean() * 0.5
        # tie points (and control points) onto the surface
        kt = torch.randint(len(pull_P), (o.ties,), device=DEV)
        tp = pull_P[kt]
        st = model.sdf((tp - CENTER.to(DEV)) / SCALE)
        rt = st * SCALE                                                         # metres
        cs = o.tie_scale if pull_c is None else pull_c[kt]
        if o.tie_dead > 0:         # a single point is only good to a few cm: within that it does not pull, or the surface copies the points' own scatter as bumps (--w-tie-patch holds the depth)
            rt = torch.sign(rt) * Fn.relu(rt.abs() - (o.tie_dead if pull_e is None else (pull_e[kt] * 0.5).clamp(max=o.tie_dead)))
        cauchy = 0.5 * cs ** 2 * torch.log1p((rt / cs) ** 2)                    # ties far off the surface barely pull
        if o.tie_l1 > 0:           # the same pull at 2 cm as at 6: squares let the surface drift a few cm for free
            cauchy = cs * torch.log1p((torch.sqrt(rt ** 2 + o.tie_l1 ** 2) - o.tie_l1) / cs)
        l_tie = (cauchy * pull_w[kt]).sum() / pull_w[kt].sum()
        # --w-tie-patch: 8 points of a patch together, so their own scatter hardly matters. Holds the depth of the surface without making it bumpy
        l_patch = torch.zeros((), device=DEV)
        if tpatch is not None:
            kp = torch.randint(len(tpatch[1]), (o.tie_patches,), device=DEV); jp = tpatch[1][kp, None] + (torch.rand(len(kp), 8, device=DEV) * tpatch[2][kp, None]).long()
            mp = (model.sdf((tpatch[0][jp].reshape(-1, 3) - CENTER.to(DEV)) / SCALE).view(-1, 8) * SCALE).clamp(-0.15, 0.15).mean(1); l_patch = (torch.sqrt(mp ** 2 + 1e-4) - 1e-2).mean()
        # free space: the line of sight from a photo to a tie point it sees is empty up to just before the point
        l_free = torch.zeros((), device=DEV)
        if o.w_free > 0:
            kf = free_idx[torch.randint(len(free_idx), (o.free,), device=DEV)]
            X, Cc = ties[obs_p[kf]], data.C[obs_c[kf]]
            dist = (X - Cc).norm(dim=-1)
            dn = (X - Cc) / dist[:, None]
            s_tie, n_tie = sdf_normal(model, (X - CENTER.to(DEV)) / SCALE)
            with torch.no_grad():
                s_tie = s_tie * SCALE
                s_cam = model.sdf((Cc - CENTER.to(DEV)) / SCALE) * SCALE
                graze = (dn * n_tie).sum(-1).abs().clamp(min=0.15)             # sine of the angle to the surface
                margin = ((0.3 + 2 * tie_sig[obs_p[kf]]) / graze).clamp(max=6.0)
                trust = torch.exp(-(s_tie.clamp(max=0) / 0.5) ** 2)             # tie 1 m inside the model: weight 0.02
                near, _, okb = ray_box(Cc, dn, blo, bhi)
                t_end = dist - margin
                span = (t_end - near).clamp(min=0)
                u = torch.rand(len(kf), device=DEV)
                tf = torch.where(torch.arange(len(kf), device=DEV) % 2 == 0, near + u * span, t_end - u * span.clamp(max=3.0))
                cam_ok = (s_cam > 0.5) if cam_open is None else cam_open[obs_c[kf]]
                ok = okb & (span > 0.1) & cam_ok
            if ok.any():
                sf = model.sdf((Cc[ok] + dn[ok] * tf[ok, None] - CENTER.to(DEV)) / SCALE) * SCALE
                l_free = (Fn.relu(0.05 - sf) * trust[ok]).sum() / trust[ok].sum().clamp(min=1e-6)   # metres
        l_cp = torch.zeros((), device=DEV)
        if cps is not None:
            cpe = cps
            if o.bend:      # the BA forced mirror pairs symmetric about y = 0: keep them symmetric about the bent plane
                cpe = torch.stack([cps[:, 0], cps[:, 1] + bend_y(model, cps[:, 0]), cps[:, 2]], -1)
            l_cp = Fn.huber_loss(model.sdf((cpe - CENTER.to(DEV)) / SCALE) * SCALE, torch.zeros(len(cps), device=DEV), delta=0.05)
        l_cpx = torch.zeros((), device=DEV)
        if cpx is not None:
            l_cpx = Fn.huber_loss(model.sdf((cpx - CENTER.to(DEV)) / SCALE) * SCALE, torch.zeros(len(cpx), device=DEV), delta=0.05)
        l_cpxp = torch.zeros((), device=DEV); l_cpxo = torch.zeros((), device=DEV)
        if cpx is not None and o.cpx_patch > 0 and it >= o.cpx_patch_start:
            # patch: a small disc around each automatic point, in the plane of the surface there, must lie on the surface
            # too. The point was matched through a flat patch, so the wall really is flat there; without this the model
            # can meet the point with a narrow bump and leave the wall around it where it was. The plane's normal comes
            # from the field over +-h (central differences), which looks past such a bump; no gradient through it.
            with torch.no_grad():
                hh = o.cpx_patch_h; c0 = CENTER.to(DEV)
                g = torch.stack([model.sdf((cpx + hh * e - c0) / SCALE) - model.sdf((cpx - hh * e - c0) / SCALE)
                                 for e in torch.eye(3, device=DEV)], -1) * SCALE / (2 * hh)
                gn = g.norm(dim=-1); nrm = g / gn[:, None].clamp(min=1e-6)
                okp = (gn > 0.6) & (gn < 1.4)          # a clean distance field around the point (not at a corner or thin part)
                ref = torch.where(nrm[:, 2:3].abs() < 0.9, torch.tensor([0.0, 0.0, 1.0], device=DEV), torch.tensor([1.0, 0.0, 0.0], device=DEV))
                t1 = torch.cross(nrm, ref.expand_as(nrm), dim=-1); t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                t2 = torch.cross(nrm, t1, dim=-1)

                def ring(r0, r1, k, cosg, maxoff):
                    # k samples per point, even over the area between radius r0 and r1 in the point's tangent plane
                    th = torch.rand(len(cpx), k, device=DEV) * 2 * math.pi
                    rr = torch.sqrt(r0 ** 2 + (r1 ** 2 - r0 ** 2) * torch.rand(len(cpx), k, device=DEV))
                    Q = cpx[:, None] + rr[..., None] * (torch.cos(th)[..., None] * t1[:, None] + torch.sin(th)[..., None] * t2[:, None])
                    Qn = nrm[okp][:, None].expand(-1, k, -1).reshape(-1, 3)
                    Q = Q[okp].reshape(-1, 3)
                    if cosg > 0 and len(Q):
                        # stay on the point's own face: drop samples where the field's normal turns away (past an edge
                        # or a corner, over a deck) or where the nearest surface is far off (a gap, another part)
                        hq = 0.05
                        gq = torch.stack([model.sdf((Q + hq * e - c0) / SCALE) - model.sdf((Q - hq * e - c0) / SCALE)
                                          for e in torch.eye(3, device=DEV)], -1)
                        gq = gq / gq.norm(dim=-1, keepdim=True).clamp(min=1e-9)
                        sq0 = model.sdf((Q - c0) / SCALE) * SCALE
                        Q = Q[((gq * Qn).sum(-1) > cosg) & (sq0.abs() < maxoff)]
                    return Q

                Qp = ring(0.0, o.cpx_patch, o.cpx_patch_k, o.cpx_patch_cos, o.cpx_patch_maxoff)
                Qo = cpx[:0]
                if o.cpx_patch_outer > o.cpx_patch:
                    Qo = ring(o.cpx_patch, o.cpx_patch_outer, o.cpx_patch_outer_k, o.cpx_patch_outer_cos, o.cpx_patch_outer_maxoff)
            if len(Qp):
                sq = model.sdf((Qp - CENTER.to(DEV)) / SCALE) * SCALE
                l_cpxp = Fn.huber_loss(sq, torch.zeros_like(sq), delta=0.05)
            if len(Qo):
                so = model.sdf((Qo - CENTER.to(DEV)) / SCALE) * SCALE
                l_cpxo = Fn.huber_loss(so, torch.zeros_like(so), delta=0.05)
        l_cpfree = torch.zeros((), device=DEV)
        if sl_cam is not None:
            with torch.no_grad():
                parts = []
                if o.points and cps is not None:
                    parts.append(torch.stack([cps[:, 0], cps[:, 1] + bend_y(model, cps[:, 0]), cps[:, 2]], -1) if o.bend else cps)
                if cpx is not None:
                    parts.append(cpx)
                Pall = torch.cat(parts)
                k = torch.randint(len(sl_cam), (o.cpfree_n,), device=DEV)
                X, Cc = Pall[sl_pt[k]], data.C[sl_cam[k]]
                dist = (X - Cc).norm(dim=-1); dn = (X - Cc) / dist[:, None]
            _, n_pt = sdf_normal(model, (X - CENTER.to(DEV)) / SCALE)
            with torch.no_grad():
                graze = (dn * n_pt).sum(-1).abs().clamp(min=0.2)               # sine of the angle to the surface
                t_end = dist - o.cpfree_margin / graze
                near, _, okb = ray_box(Cc, dn, blo, bhi)
                span = (t_end - near).clamp(min=0)
                u = torch.rand(len(k), device=DEV)
                tf = torch.where(torch.rand(len(k), device=DEV) < 0.25, near + u * span, t_end - u * span.clamp(max=1.5))
                ok = okb & (span > 0.05) & sl_open[sl_cam[k]]
            if ok.any():
                sf = model.sdf((Cc[ok] + dn[ok] * tf[ok, None] - CENTER.to(DEV)) / SCALE) * SCALE
                with torch.no_grad():
                    wt = torch.exp(-(sf.clamp(max=0) / 0.6) ** 2)               # 1.2 m inside the model: hidden, weight 0.02
                l_cpfree = (Fn.relu(0.01 - sf) * wt).sum() / wt.sum().clamp(min=1e-6)
        l_cps = torch.zeros((), device=DEV)
        if cps_solid is not None and it >= o.cp_solid_start:
            ci, cdir, clen = cps_solid
            with torch.no_grad():
                base = cps[ci]
                if o.bend:
                    base = torch.stack([base[:, 0], base[:, 1] + bend_y(model, base[:, 0]), base[:, 2]], -1)
                t = o.cp_solid_margin + torch.rand((len(ci), o.cp_solid_n), device=DEV) * (clen[:, None] - o.cp_solid_margin).clamp(min=0.02)
                Ps = (base[:, None, :] + cdir[:, None, :] * t[..., None]).reshape(-1, 3)
            ss = model.sdf((Ps - CENTER.to(DEV)) / SCALE) * SCALE
            l_cps = Fn.relu(ss + 0.02).mean()                                    # metres: at least 2 cm inside
        l_cpa = torch.zeros((), device=DEV)
        if cps_air is not None and it >= o.cp_air_start:
            with torch.no_grad():
                base_a = torch.stack([cps[:, 0], cps[:, 1] + bend_y(model, cps[:, 0]), cps[:, 2]], -1) if o.bend else cps
            l_cpa = cp_air_loss(model, base_a, data.C, cps_air, o.cp_air_n, o.cp_air_margin, o.cp_air_len, o.cp_air_slope)
        # smoothness: normals 5 cm apart on the surface should agree (rendered surface points + tie points)
        l_smooth = torch.zeros((), device=DEV)
        if o.w_smooth > 0:
            with torch.no_grad():
                hro, hrd = ro[hit], rd[hit]
                good = r["opacity"] > 0.5
                ps = torch.cat([hro[good] + hrd[good] * r["depth"][good, None], (tp[:2048] - CENTER.to(DEV)) / SCALE])
                eps = torch.randn_like(ps)
                eps = eps / eps.norm(dim=-1, keepdim=True) * (0.05 / SCALE)
                if smooth_r:                  # --smooth-robust: places 5 to 15 cm apart
                    eps = eps / 0.05 * (smooth_r[0] + torch.rand(len(ps), 1, device=DEV) * (smooth_r[1] - smooth_r[0]))
            _, _, _, g1 = model.sdf_grad(ps)
            _, _, _, g2 = model.sdf_grad(ps + eps)
            n1 = g1 / (g1.norm(dim=-1, keepdim=True) + 1e-6); n2 = g2 / (g2.norm(dim=-1, keepdim=True) + 1e-6)
            l_smooth = ((n1 - n2) ** 2).sum(-1)
            # squares pull hardest at real edges and hardly at lumps of a few cm; with --smooth-robust every bend above c is pulled equally: flat faces, sharp edges
            l_smooth = (torch.sqrt(l_smooth + o.smooth_robust ** 2) - o.smooth_robust).mean() if o.smooth_robust > 0 else l_smooth.mean()
        # plane directions (--w-axis): rendered surface points next to a flat face of the user's model; normals within
        # the cone around that face's direction are pulled onto it (full weight up to cone[0] degrees, none from cone[1]
        # on, so the curved hull and fittings standing off a wall are left alone). The network's own normal (no prior
        # union), so it also learns where the prior is the surface.
        l_axis = torch.zeros((), device=DEV)
        if ax_lab is not None and it >= o.axis_start:
            with torch.no_grad():
                good = r["opacity"] > 0.5
                pa = ro[hit][good] + rd[hit][good] * r["depth"][good, None]
                lab = axis_at(pa * SCALE + CENTER.to(DEV))
                sel = lab >= 0
                pa, lab = pa[sel][:o.axis_n], lab[sel][:o.axis_n]
            if len(pa):
                with torch.enable_grad():
                    qa = pa.detach().requires_grad_(True)
                    sa = model.net_sdf(qa)
                    ga = torch.autograd.grad(sa, qa, torch.ones_like(sa), create_graph=True)[0]
                na_ = ga / (ga.norm(dim=-1, keepdim=True) + 1e-9)
                ca = (na_ * ax_dir[lab]).sum(-1).abs().clamp(max=1.0)
                with torch.no_grad():
                    ang = torch.rad2deg(torch.acos(ca.clamp(max=1 - 1e-7)))
                    wa = ((ax_c1 - ang) / (ax_c1 - ax_c0)).clamp(0, 1)
                l_axis = (wa * (1 - ca)).mean() * ramp(o.axis_start)
        # fairness ("batten" along the ship): the third difference of the SDF at +-0.5h and +-1.5h along the surface, in the
        # surface direction closest to the ship's length, is h^3 f'''. It is zero for any constant curvature (bilge, camber,
        # flare) and for lines running along the ship (strakes, deck edges); swells a few metres long make it large.
        # Robust: saturates at real edges, openings and fittings. Normals are too noisy for this (about 10 degrees point to point).
        l_fair = torch.zeros((), device=DEV)
        if o.w_fair > 0 and it >= o.fair_start:
            with torch.no_grad():         # --fair-axes xyz: also up the walls and across the fore/aft faces and decks
                good = r["opacity"] > 0.5
                pa = (ro[hit][good] + rd[hit][good] * r["depth"][good, None])[:o.fair]
                _, na = sdf_normal(model, pa)
                P0, TG, AX = [], [], []
                for a_, ax in enumerate(o.fair_axes):
                    e = torch.zeros(3, device=DEV); e["xyz".index(ax)] = 1.0
                    tg = e - (na @ e)[:, None] * na
                    keep = tg.norm(dim=-1) > 0.6                   # skip surfaces facing along this axis
                    P0.append(pa[keep]); TG.append(tg[keep] / tg[keep].norm(dim=-1, keepdim=True))
                    AX.append(torch.full((int(keep.sum()),), a_, device=DEV))
                p0, tg, axi = torch.cat(P0), torch.cat(TG), torch.cat(AX)
                q = torch.cat([p0 + tg * (k * o.fair_h / SCALE) for k in (1.5, 0.5, -0.5, -1.5)])
            if len(p0):
                sq = model.sdf(q).reshape(4, -1) * SCALE           # metres
                d3 = sq[0] - 3 * sq[1] + 3 * sq[2] - sq[3]
                f3 = d3 ** 2 / (d3 ** 2 + o.fair_c ** 2)
                cnt = torch.bincount(axi, minlength=len(o.fair_axes)).clamp(min=1).float()
                l_fair = (torch.zeros(len(o.fair_axes), device=DEV).index_add(0, axi, f3) / cnt).sum() * ramp(o.fair_start)
        # solid hull: below the lowest open deck (--solid-below) a point with hull wall further out to its side (same x
        # and z) is inside the ship. Photos only see the outside, so without this the model stays a hollow shell
        l_solid = torch.zeros((), device=DEV)
        if o.w_solid > 0 and it >= o.solid_start:
            if solid_pts is None or (it - o.solid_start) % o.solid_every == 0:
                solid_pts = enclosed_points(model, blo, bhi, o.solid_below)        # changes slowly: refresh now and then
            if len(solid_pts):
                Ps = solid_pts[torch.randint(len(solid_pts), (o.solid,), device=DEV)] + (torch.rand(o.solid, 3, device=DEV) - 0.5) * 0.25
                l_solid = Fn.relu(model.sdf((Ps - CENTER.to(DEV)) / SCALE) * SCALE + 0.05).mean()   # metres
        # line of sight (--w-vis): air that no training photo can see (the model's own surfaces block every view) must
        # be solid; photos only show the outside, and without this inner cavities and tunnels survive. Refreshed now
        # and then on a coarse grid; at the same time free-space lines that cross more than --free-solid metres of the
        # model are dropped (mismatched ties or wrong camera poses: they would dig tunnels through the superstructure)
        l_vis = torch.zeros((), device=DEV)
        if (o.w_vis > 0 or o.free_solid > 0) and it >= o.vis_start and (it - o.vis_start) % o.vis_every == 0:
            tv = time.time()
            Gv, gorg = grid_sdf(model, box_lo, box_hi, o.vis_step, chunk=50_000)     # 200k chunks: +2 GB peak
            msg = f"line of sight at step {it}:"
            if o.w_vis > 0:
                un = unseen_air(Gv, gorg, o.vis_step, vcams, near=o.vis_near, grow_m=o.vis_grow)
                unseen_pts = gorg + torch.nonzero(un).float() * o.vis_step
                unseen_pts = unseen_pts[~model.air_at(unseen_pts)]
                msg += f" {len(unseen_pts) * o.vis_step ** 3:.0f} m3 of air no photo sees;"
            if o.free_solid > 0:
                sol = solid_on_lines(Gv, gorg, o.vis_step, fA, fB)
                ok_ = fseg & (sol <= o.free_solid)
                if cam_open is not None:      # lines from cameras standing on board in open air are kept
                    ok_ = ok_ | (fseg & (cam_board & cam_open)[obs_c])
                free_idx = torch.nonzero(ok_ | ~fseg).squeeze(1)
                msg += f" {int((~ok_ & fseg).sum())} of {len(obs_p)} free-space lines cross > {o.free_solid:g} m of solid (dropped);"
            del Gv
            torch.cuda.empty_cache()          # its big blocks would otherwise stay reserved for the rest of the run
            print(msg + f" {time.time() - tv:.0f} s", flush=True); log.write(msg + "\n")
        if o.w_vis > 0 and unseen_pts is not None and len(unseen_pts):
            Pv = unseen_pts[torch.randint(len(unseen_pts), (o.vis,), device=DEV)] + (torch.rand(o.vis, 3, device=DEV) - 0.5) * o.vis_step
            l_vis = Fn.relu(model.sdf((Pv - CENTER.to(DEV)) / SCALE) * SCALE + 0.05).mean() * ramp(o.vis_start)   # metres
        # flat clear decks (--flat): the surface lies on the plane of their control points, with free space above
        l_flat = torch.zeros((), device=DEV)
        for patch in patches:
            Pf, nf = sample_flat(patch, 2048)
            if o.bend:
                Pf = torch.stack([Pf[:, 0], Pf[:, 1] + bend_y(model, Pf[:, 0]), Pf[:, 2]], -1)
            s0 = model.sdf((Pf - CENTER.to(DEV)) / SCALE) * SCALE
            s1 = model.sdf((Pf + 0.3 * nf - CENTER.to(DEV)) / SCALE) * SCALE
            l_flat = l_flat + Fn.huber_loss(s0, torch.zeros_like(s0), delta=0.05) + Fn.relu(0.25 - s1).mean()
        # deck air (from the prior file): the layer above open decks stays empty
        l_deckair = torch.zeros((), device=DEV)
        if air_pts is not None:
            if o.air_near > 0 and (it - 1) % 250 == 0 or air_use is None:       # only the open cells the surface is close to, now and then looked up again
                with torch.no_grad():
                    sa = torch.cat([model.sdf((a - CENTER.to(DEV)) / SCALE) * SCALE for a in air_pts.split(40000)])
                near_ = sa < o.air_near if o.air_near > 0 else torch.ones_like(sa, dtype=torch.bool); air_use = air_pts[near_] if near_.any() else air_pts; air_j = torch.full((len(air_use), 1), float(o.air_jitter), device=DEV)
                if tight is not None and near_.any():
                    tight.refresh(model); off_a = tight.offset(air_use); has = torch.isfinite(off_a); real = ~has | (sa[near_] > off_a); air_j[has] = 0.0; n_a = len(air_use); air_use, air_j = air_use[real], air_j[real]
                    if it % 1000 < 251 or air_first: print(f"open space: {int(has.sum())} of the {n_a} cells near the surface have checked points around them; {int((~real).sum())} of those lie behind the points and are left alone", flush=True)
                if it % 1000 < 251 or air_first: print(f"open space: {float((sa < 0).sum()) * float(model.prior_step) ** 3:.1f} m3 of it still solid, {len(air_use)} cells near the surface", flush=True); air_first = False
            ka = torch.randint(len(air_use), (o.deckair,), device=DEV); Pa = air_use[ka] + (torch.rand(o.deckair, 3, device=DEV) - 0.5) * model.prior_step * air_j[ka]
            with local_only(model, o.air_local): l_deckair = Fn.relu(o.air_margin - model.sdf((Pa - CENTER.to(DEV)) / SCALE) * SCALE).mean()
        l_sight = torch.zeros((), device=DEV)       # checked lines of sight: nothing solid before their points
        if sight is not None:
            if sight.at is None or (it - it0) % o.sight_every == 0:
                t_ = time.time(); tight.refresh(model) if tight is not None else None; n_, b_, u_, th_ = sight.follow(model, tight=tight); print(f"lines of sight: {b_} of {n_} run into something ({100 * b_ / n_:.1f} %), {u_} of them can be opened, median {100 * th_:.0f} cm thick ({time.time() - t_:.0f} s)", flush=True)
                if DEV == "cuda": torch.cuda.empty_cache()
            with local_only(model, o.air_local): l_sight = sight.loss(model, o.sight_n) * min(1.0, (it - it0) / 100)
        # cameras standing on board in open air: no solid within --camair-r of them
        l_camair = torch.zeros((), device=DEV)
        if o.w_camair > 0 and cam_open is not None:
            air = cam_board & cam_open & ~data.drop
            if air.any():
                l_camair = Fn.relu(o.camair_r - model.sdf((data.C[air] - CENTER.to(DEV)) / SCALE) * SCALE).mean()
        # prior tracking (--w-track): near the prior's surface the network itself is at least as solid as the prior
        # (--track-gap more). With the union alone (min of the two) the network gets no gradient wherever the prior is
        # the surface, so photos, control points and ties could never lift a prior deck that is too low (run 13: the
        # aft deck stayed on the prior, 0.2-0.55 m under its control points; the network's own deck had sunk 1.5 m)
        l_track = torch.zeros((), device=DEV)
        if o.w_track > 0 and hasattr(model, "prior_grid"):
            Pt = trk_lo + torch.rand(o.track * 8, 3, device=DEV) * (trk_hi - trk_lo)
            qt = (Pt - CENTER.to(DEV)) / SCALE
            with torch.no_grad():
                sp = model.prior_sdf(qt) * SCALE                                    # metres, inf: no prior
            band = (sp > -o.track_in) & (sp < o.track_out)
            qt, sp = qt[band][:o.track], sp[band][:o.track]
            if len(qt):
                l_track = Fn.relu(model.net_sdf(qt) * SCALE - sp + o.track_gap).mean()
        fade = 1.0 if it <= half else 1.0 - (1.0 - o.tie_fade) * (it - half) / max(1, o.iters - half)
        loss = (l_rgb + o.w_mask * l_mask + o.w_eik * l_eik + o.w_carve * l_carve + o.w_tie * fade * l_tie
                + o.w_asym * l_asym + o.w_cp * l_cp + o.w_cpx * l_cpx + o.w_cpx_patch * l_cpxp + o.w_cpx_patch_outer * l_cpxo + o.w_cpfree * l_cpfree + o.w_cp_solid * l_cps + o.w_cp_air * l_cpa + o.w_smooth * l_smooth + o.w_free * l_free + o.w_solid * l_solid
                + o.w_flat * l_flat + o.w_fair * l_fair + o.w_vis * l_vis + o.w_camair * l_camair + o.w_deckair * l_deckair
                + o.w_track * l_track + o.w_axis * l_axis + o.w_ncc * l_ncc + o.w_sight * l_sight + o.w_tie_patch * l_patch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it >= ema_it and (it - ema_it) % (o.ema_every if o.lean else 1) == 0:                 # average of the weights over the last part: the surface stops wandering
            with torch.no_grad():
                now_ = [q.detach().to("cpu") for q in model.parameters()] if o.lean and DEV == "cuda" else [q.detach() for q in model.parameters()]     # --lean: kept in main memory
                if ema is None:
                    ema = [q.clone() for q in now_]
                else:
                    dec_ = o.ema_decay ** (o.ema_every if o.lean else 1); torch._foreach_mul_(ema, dec_); torch._foreach_add_(ema, now_, alpha=1 - dec_)
        if it % 100 == 0 or it == it0 + 1:
            msg = (f"it {it:6d}  loss {loss.item():.4f}  rgb {l_rgb.item():.4f}  mask {l_mask.item():.4f}  eik {l_eik.item():.4f}  "
                   f"carve {l_carve.item():.5f}  free {l_free.item():.5f}  solid {l_solid.item():.4f}  flat {l_flat.item():.4f}  cp {l_cp.item():.4f}  cpx {l_cpx.item():.4f}  cpxp {l_cpxp.item():.4f}  cpxo {l_cpxo.item():.4f}  cpfree {l_cpfree.item():.4f}  cpsolid {l_cps.item():.4f}  cpair {l_cpa.item():.4f}  tie {l_tie.item():.5f}  smooth {l_smooth.item():.4f}  fair {l_fair.item():.4f}  vis {l_vis.item():.4f}  camair {l_camair.item():.4f}  deckair {l_deckair.item():.4f}  track {l_track.item():.4f}  axis {l_axis.item():.4f}  asym {l_asym.item() * 100:.1f}cm  "
                   f"inv_s {model.inv_s().item():.0f}  levels {model.grid.n_active}  rays {int(hit.sum())}  "
                   + (f"deck rays {int(extra.sum())}, hits {int(d_hit.sum())} ({int(d_mine.sum())} marked, weight "
                      f"{w_deck[d_mine].mean().item() if d_mine.any() else 0:.2f})  " if deck_now else "")
                   + (depth_() if chk_P is not None else "") + (f"through {op[thr].mean().item():.3f}  " if thr.any() else "") + (f"sight {l_sight.item():.4f}  " if sight is not None else "")
                   + (f"patches alike {sum(a * b for a, b in n_like) / max(1, sum(b for _, b in n_like)):.3f} ({sum(b for _, b in n_like) // len(n_like)} a step)  " if n_like else "")
                   + (f"areas {err_rgb[extra].mean().item():.4f} ({int(extra.sum())} rays), rest {err_rgb[inside & ~extra].mean().item():.4f}  " if o.zone_rays > 0 else "")
                   + (f"mirror y at x 5/50/95: {bend_cm(model)}  " if o.bend else "") +
                   f"gpu {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}/{torch.cuda.memory_reserved() / 2 ** 30:.1f} GB  "
                   f"{(time.time() - t0) / 60:.1f} min")
            torch.cuda.reset_peak_memory_stats()
            print(msg, flush=True); log.write(msg + "\n"); log.flush(); n_like = []
        if it % 2000 == 0 or it == (o.stop_at or o.iters):
            sd = dict(model.state_dict())
            if ema is not None:
                for (n_, _), e in zip(model.named_parameters(), ema):
                    sd[n_] = e.clone()
            torch.save(dict(model=sd, n_img=len(data.meta), iteration=it, box_lo=box_lo, box_hi=box_hi, averaged=ema is not None,
                            names=[m["name"] for m in data.meta], hold=[m["hold"] for m in data.meta],
                            drop=[m["drop"] for m in data.meta], cp_override=CP_OVERRIDE, cam_override=CAM_OVERRIDE, through=THROUGH,
                            deck=dict(photos=o.deck_photos, zones=o.deck_zones, rays=o.deck_rays, w_photo=o.w_deck_photo,
                                      w_other=o.w_deck_other) if deck_on else None), out / "model.pt")
            if o.pose:
                w = (o.pose_max * torch.tanh(model.cam_rot.detach())).cpu().numpy()
                with open(out / "camera_corrections.csv", "w", encoding="utf-8") as fh:
                    fh.write("photo,rx_mrad,ry_mrad,rz_mrad,pixels\n")
                    for k_, m_ in enumerate(data.meta):
                        fh.write(f"{m_['name']},{w[k_, 0] * 1e3:.3f},{w[k_, 1] * 1e3:.3f},{w[k_, 2] * 1e3:.3f},{np.linalg.norm(w[k_]) * float(m_['fx']):.2f}\n")


# ----------------------------------------------------------------------------------------------- meshing
TETS = [(0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7), (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7)]


def tet_table():
    """For each of 16 inside-codes: up to 2 triangles, each as 3 edges (local vertex pairs); -1 = none."""
    tab = -np.ones((16, 2, 3, 2), np.int64)
    for code in range(16):
        ins = [k for k in range(4) if code >> k & 1]
        outs = [k for k in range(4) if not code >> k & 1]
        if len(ins) in (1, 3):
            a = ins[0] if len(ins) == 1 else outs[0]
            others = [k for k in range(4) if k != a]
            tab[code, 0] = [(a, others[0]), (a, others[1]), (a, others[2])]
        elif len(ins) == 2:
            (a, b), (c, d) = ins, outs
            tab[code, 0] = [(a, c), (a, d), (b, d)]
            tab[code, 1] = [(a, c), (b, d), (b, c)]
    return torch.tensor(tab, device=DEV)


@torch.no_grad()
def fill_voids(G, step, open_air=None):
    """Make empty cells that cannot be reached from the sides or the top of the volume solid (hollow insides).
    The bottom face is the waterline cut, so it does not count as open air; open_air cells (deck air) count as reached."""
    empty = G >= 0
    reach = torch.zeros_like(empty)
    if open_air is not None:
        reach |= open_air & empty
    reach[0] |= empty[0]; reach[-1] |= empty[-1]
    reach[:, 0] |= empty[:, 0]; reach[:, -1] |= empty[:, -1]; reach[:, :, -1] |= empty[:, :, -1]
    for _ in range(20000):
        g = reach.clone()
        g[1:] |= reach[:-1]; g[:-1] |= reach[1:]
        g[:, 1:] |= reach[:, :-1]; g[:, :-1] |= reach[:, 1:]
        g[:, :, 1:] |= reach[:, :, :-1]; g[:, :, :-1] |= reach[:, :, 1:]
        g &= empty
        if torch.equal(g, reach):
            break
        reach = g
    void = empty & ~reach
    G[void] = -step
    print(f"filled {int(void.sum()) * step ** 3:.0f} m3 of enclosed empty space", flush=True)


@torch.no_grad()
def extract(model, lo, hi, step, chunk=200_000, fill=True, cams=None, vis_grow=0.5, sight=None, keep=None, open_boxes=None):
    """Marching tetrahedra on a grid symmetric in y (centre sample on Y = 0). Returns V (BA metres), F.
    cams: fill the air that none of these cameras can see (no inner walls where no photo looks).
    sight: (A, B) camera centres and clicked control points (BA metres): the air on those lines was seen, keep it.
    keep: .npz for what the filling changed on this grid (tools_shipsdf_fine.py puts it on a finer mesh).
    open_boxes: (n, 6) x0 x1 y0 y1 z0 z1 where unseen air is NOT filled: in a recess behind an arm the trained surface is all there is (25 Dec 2026)."""
    ny_half = int(math.ceil(hi[1] / step))
    xs = torch.arange(lo[0], hi[0] + 1e-6, step, device=DEV)
    ys = torch.arange(-ny_half, ny_half + 1, device=DEV) * step
    zs = torch.arange(lo[2], hi[2] + 1e-6, step, device=DEV)
    nx, ny, nz = len(xs), len(ys), len(zs)
    G = torch.empty(nx, ny, nz, device=DEV)
    for i in range(nx):
        P = torch.stack(torch.meshgrid(xs[i:i + 1], ys, zs, indexing="ij"), -1).reshape(-1, 3)
        s = torch.cat([model.sdf((P[k:k + chunk] - CENTER.to(DEV)) / SCALE) for k in range(0, len(P), chunk)])
        G[i] = s.view(ny, nz)
    org = torch.tensor([float(lo[0]), -ny_half * step, float(lo[2])], device=DEV)
    raw = G.clone() if keep else None
    keep_air = None
    if hasattr(model, "prior_air"):              # deck air: never filled
        keep_air = torch.zeros(nx, ny, nz, dtype=torch.bool, device=DEV)
        for i in range(nx):
            P = torch.stack(torch.meshgrid(xs[i:i + 1], ys, zs, indexing="ij"), -1).reshape(-1, 3)
            keep_air[i] = model.air_at(P).view(ny, nz)
        print(f"deck air kept open: {int(keep_air.sum()) * step ** 3:.0f} m3", flush=True)
    if cams is not None:
        extra = None
        if sight is not None and len(sight[0]):
            extra = torch.zeros(nx, ny, nz, dtype=torch.bool, device=DEV)
            A, B = sight
            L = (B - A).norm(dim=-1).clamp(min=1e-6); d = (B - A) / L[:, None]
            nmax = torch.tensor([nx, ny, nz], device=DEV)
            for k0 in range(0, len(A), 2000):
                a, dd, ll = A[k0:k0 + 2000], d[k0:k0 + 2000], L[k0:k0 + 2000]
                ts = torch.arange(0.0, float(ll.max()), 0.5 * step, device=DEV)
                P = a[:, None] + dd[:, None] * ts[None, :, None]
                keepm = ts[None] < (ll[:, None] - 0.15)                 # stop 15 cm short of the point (it is on the surface)
                ii = torch.round((P[keepm] - org) / step).long()
                ok = ((ii >= 0) & (ii < nmax)).all(-1)
                ii = ii[ok]
                extra[ii[:, 0], ii[:, 1], ii[:, 2]] = True
            print(f"sight lines to clicked control points: {len(A)}, {int((extra & (G >= 0)).sum()) * step ** 3:.0f} m3 of air on them", flush=True)
        un = unseen_air(G * SCALE, org, step, cams, grow_m=vis_grow, extra_seen=extra)
        if keep_air is not None:
            un &= ~keep_air
        if open_boxes is not None and len(open_boxes):
            was = int(un.sum())
            for b in open_boxes:
                ix, iy, iz = [((g >= b[2 * a]) & (g <= b[2 * a + 1])) for a, g in enumerate((xs, ys, zs))]
                un &= ~(ix[:, None, None] & iy[None, :, None] & iz[None, None, :])
            print(f"recesses ({len(open_boxes)} boxes) left as trained: {(was - int(un.sum())) * step ** 3:.1f} m3 of unseen air not filled", flush=True)
        G[un] = -0.5 * step / SCALE
        # the filled cells are cubes: blur the field around them (2 x 3-cell box, about 1 cell sigma) against steps
        near = Fn.max_pool3d(un[None, None].float(), 5, 1, 2)[0, 0] > 0
        Gb = G[None, None]
        for _ in range(2):
            Gb = Fn.avg_pool3d(Gb, 3, 1, 1, count_include_pad=False)
        G[near] = Gb[0, 0][near]
        del Gb, near
        print(f"filled {int(un.sum()) * step ** 3:.0f} m3 of air that no photo sees ({len(cams['C'])} cameras)", flush=True)
    if fill:
        fill_voids(G, step, keep_air)
    if keep:
        dG = (G - raw).reshape(-1); ii = torch.nonzero(dG)[:, 0]
        np.savez(keep, org=org.cpu().numpy(), step=step, dims=np.array([nx, ny, nz]), idx=ii.cpu().numpy(), val=(dG[ii] * SCALE).cpu().numpy())
        print(f"filling kept in {keep}: {len(ii)} grid points changed", flush=True)
        del raw, dG, ii
    tab = tet_table()
    off = OFF8.to(DEV)
    Vs, Fs, keys_all = [], [], []
    stride = torch.tensor([ny * nz, nz, 1], device=DEV)
    slab = 64
    for i0 in range(0, nx - 1, slab):
        i1 = min(nx - 1, i0 + slab)
        sub = G[i0:i1 + 1]
        corners = torch.stack([sub[o[0]:o[0] + i1 - i0, o[1]:o[1] + ny - 1, o[2]:o[2] + nz - 1] for o in off.tolist()], -1)
        cell = (corners.min(-1).values < 0) & (corners.max(-1).values >= 0)
        ci = torch.nonzero(cell)
        if len(ci) == 0:
            continue
        ci[:, 0] += i0
        cv = (ci[:, None, :] + off[None])                          # M x 8 x 3 grid vertex coords
        vid = (cv * stride).sum(-1)                               # M x 8 global vertex ids
        val = G[cv[..., 0], cv[..., 1], cv[..., 2]]               # M x 8
        tv = torch.tensor(TETS, device=DEV)
        tvid = vid[:, tv].reshape(-1, 4)                          # (6M) x 4
        tval = val[:, tv].reshape(-1, 4)
        tco = cv[:, tv].reshape(-1, 4, 3)
        code = ((tval < 0).long() * torch.tensor([1, 2, 4, 8], device=DEV)).sum(-1)
        keep = (code > 0) & (code < 15)
        tvid, tval, tco, code = tvid[keep], tval[keep], tco[keep], code[keep]
        tri = tab[code]                                           # T x 2 x 3 x 2
        valid = tri[:, :, 0, 0] >= 0                              # T x 2
        tidx = torch.nonzero(valid)                               # rows: (tet, which)
        e = tri[tidx[:, 0], tidx[:, 1]]                           # K x 3 x 2 local vertex pairs
        t_of = tidx[:, 0]
        ga = torch.gather(tvid[t_of], 1, e[..., 0]); gb = torch.gather(tvid[t_of], 1, e[..., 1])
        va = torch.gather(tval[t_of], 1, e[..., 0]); vb = torch.gather(tval[t_of], 1, e[..., 1])
        ca = tco[t_of][torch.arange(len(t_of), device=DEV)[:, None], e[..., 0]].float()
        cb = tco[t_of][torch.arange(len(t_of), device=DEV)[:, None], e[..., 1]].float()
        tt = (va / (va - vb)).clamp(0, 1)[..., None]
        pos = ca + (cb - ca) * tt                                 # K x 3 x 3 in grid units
        a_, b_ = torch.minimum(ga, gb), torch.maximum(ga, gb)
        keys = a_ * (nx * ny * nz) + b_
        # orientation: normal must point from inside (sdf < 0) to outside
        ins = (tval[t_of] < 0).float()
        cin = (tco[t_of].float() * ins[..., None]).sum(1) / ins.sum(1, keepdim=True)
        cout = (tco[t_of].float() * (1 - ins)[..., None]).sum(1) / (1 - ins).sum(1, keepdim=True)
        nrm = torch.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0], dim=-1)
        flip = (nrm * (cout - cin)).sum(-1) < 0
        keys[flip] = keys[flip][:, [0, 2, 1]]
        pos[flip] = pos[flip][:, [0, 2, 1]]
        keys_all.append(keys.reshape(-1)); Vs.append(pos.reshape(-1, 3))
    keys = torch.cat(keys_all); pos = torch.cat(Vs)
    uk, inv = torch.unique(keys, return_inverse=True)
    V = torch.zeros(len(uk), 3, device=DEV).index_copy_(0, inv, pos)
    F = inv.view(-1, 3)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    org = torch.tensor([lo[0], -ny_half * step, lo[2]], device=DEV)
    return (V * step + org).cpu().numpy(), F.cpu().numpy()


KEEP_POINTS = "work-rs-data2/ship-points/dense2/points.npz"     # checked surface points (6+ photos each), tools_ship_dense.py


def keep_points(f):
    """the points that tell a real loose piece (gangway free in its notch, boat, crane hook) from a crumb; None = the old rule only"""
    f = KEEP_POINTS if f == "auto" else f
    if f in (None, "", "none") or not Path(f).is_file():
        return None
    z = np.load(f); X = z["X"]
    return X[z["n_ph"] >= 6] if "n_ph" in z.files else X


@torch.no_grad()
def seen_pieces(V, Ft, flab, keepf, pts, r=0.12, least=20, size=0.4, most=400):
    """(25 Dec 2026) loose pieces that checked points lie on: at least `least` points within r of the piece and closer to it than to the rest"""
    Vt = torch.as_tensor(np.asarray(V), dtype=torch.float32, device=DEV); P = torch.as_tensor(pts, dtype=torch.float32, device=DEV)
    q = torch.nonzero(~keepf).squeeze(1)
    if not len(q):
        return [], []
    fs, ls = Ft[q], flab[q]; tri = Vt[fs]; S = torch.cat([tri.mean(1), tri.reshape(-1, 3)]); L = torch.cat([ls, ls.repeat_interleave(3)])
    lo_, hi_ = S.min(0).values - r, S.max(0).values + r
    M = torch.cat([Vt[a].mean(1) for a in Ft[keepf].split(2_000_000)]); M = M[((M > lo_) & (M < hi_)).all(1)]
    near = lambda a, B: torch.cat([torch.cdist(b, B).min(1).values for b in a.split(256)]) if len(B) else torch.full((len(a),), 9.0, device=DEV)
    ids, cnt = torch.unique(ls, return_counts=True); o = torch.argsort(-cnt)[:most]; good, bad = [], []
    for i, c in zip(ids[o].tolist(), cnt[o].tolist()):
        X = S[L == i]; lo, hi = X.min(0).values, X.max(0).values; n = 0
        if float((hi - lo).max()) < size:
            continue
        p = P[((P > lo - r) & (P < hi + r)).all(1)]
        if len(p) >= least:
            d = near(p, X); p, d = p[d < r], d[d < r]
            if len(p) >= least:
                n = int((d < near(p, M[((M > lo - 2 * r) & (M < hi + 2 * r)).all(1)])).sum())
        t = f"x {float(lo[0]):.1f}-{float(hi[0]):.1f} y {float(lo[1]):.1f}-{float(hi[1]):.1f} z {float(lo[2]):.1f}-{float(hi[2]):.1f} ({c} faces, {n} points)"
        (good if n >= least else bad).append((i, t))
    return good, bad


@torch.no_grad()
def drop_loose(V, F, min_share, pts=None):
    """Keep the largest connected piece, every piece with at least min_share of its faces and (pts) every piece that checked points lie on; drop the rest."""
    Ft = torch.as_tensor(F, device=DEV).long()
    lab = torch.arange(len(V), device=DEV)
    for _ in range(100000):
        m = lab[Ft].min(1).values
        new = lab.clone().scatter_reduce_(0, Ft.reshape(-1), m.repeat_interleave(3), reduce="amin")
        new = new[new]                                            # pointer jumping
        if torch.equal(new, lab):
            break
        lab = new
    flab = lab[Ft[:, 0]]
    ids, cnt = torch.unique(flab, return_counts=True)
    keep_ids = ids[cnt >= cnt.max() * min_share]
    keepf = torch.isin(flab, keep_ids)
    good, bad = seen_pieces(V, Ft, flab, keepf, pts) if pts is not None else ([], [])
    if good:
        keep_ids = torch.cat([keep_ids, torch.tensor([i for i, _ in good], device=keep_ids.device, dtype=keep_ids.dtype)])
        keepf = torch.isin(flab, keep_ids)
    used = torch.zeros(len(V), dtype=torch.bool, device=DEV); used[Ft[keepf].reshape(-1)] = True
    remap = torch.cumsum(used.long(), 0) - 1
    V2 = V[used.cpu().numpy()]
    F2 = remap[Ft[keepf]].cpu().numpy()
    info = (f"pieces: {len(ids)}; kept {len(keep_ids)} (largest {int(cnt.max())} faces), "
            f"dropped {int((~keepf).sum())} faces in {len(ids) - len(keep_ids)} loose pieces")
    info += "".join(f"\n  kept, checked points lie on it: {t}" for _, t in good[:12]) + "".join(f"\n  dropped: {t}" for _, t in bad[:8])
    return V2, F2, info


@torch.no_grad()
def vertex_colors(model, V, chunk=100_000):
    out = []
    Vt = torch.tensor(V, dtype=torch.float32, device=DEV)
    code = model.app.weight.mean(0, keepdim=True)
    for k in range(0, len(Vt), chunk):
        p = (Vt[k:k + chunk] - CENTER.to(DEV)) / SCALE
        s, feat, h, g = model.sdf_grad(p)
        n = g / (g.norm(dim=-1, keepdim=True) + 1e-6)
        x = torch.cat([model.cgrid((p + 1) / 2), feat, n, -n, code.expand(len(p), -1)], -1)
        out.append(torch.sigmoid(model.c(x)).detach())
    return (torch.cat(out).cpu().numpy() * 255).round().astype(np.uint8)


def write_obj(path, V, F):
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(f"v {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in V))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))


def mesh(o):
    out = Path(o.out)
    ck = torch.load(out / "model.pt", map_location=DEV, weights_only=False)
    global CP_OVERRIDE, CAM_OVERRIDE
    if CP_OVERRIDE is None and ck.get("cp_override"):      # the control points the run was trained with
        CP_OVERRIDE = ck["cp_override"]
        print(f"control points as in training: {', '.join(k.split()[-1] for k in CP_OVERRIDE)} overridden", flush=True)
    if CAM_OVERRIDE is None and ck.get("cam_override"):    # the camera poses the run was trained with
        CAM_OVERRIDE = ck["cam_override"]
        print(f"camera poses as in training: {', '.join(n[:40] for n in CAM_OVERRIDE)} overridden", flush=True)
    model = ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to(DEV)
    ck["model"].setdefault("bend", torch.zeros(3, device=DEV))     # runs from before --bend
    ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device=DEV))     # runs from before --pose
    model.load_state_dict(ck["model"])
    if o.prior_mesh:
        pz = np.load(o.prior_mesh)
        model.set_prior(pz["grid"], pz["org"], float(pz["step"]), pz["air"] if "air" in pz.files else None)
        print(f"prior {o.prior_mesh} added for the mesh", flush=True)
    model.eval()
    t0 = time.time()
    cams = None
    if not o.no_vis_fill:     # the photos of the run (held-out ones too), without the dropped ones
        drop = set(n for n, d in zip(ck["names"], ck.get("drop", [False] * len(ck["names"]))) if d)
        if o.trust:
            drop |= {l.split("\t")[0] for l in open(o.trust, encoding="utf-8") if "\t" in l and float(l.split("\t")[1]) > 0.6}
        use = set(ck["names"]) - drop
        cl = [c for c in read_cams(o.ba) if c["name"] in use]
        t = lambda k: torch.tensor(np.array([c[k] for c in cl]), dtype=torch.float32, device=DEV)
        cams = vis_cams(t("R"), torch.tensor(np.array([-c["R"].T @ c["t"] for c in cl]), dtype=torch.float32, device=DEV),
                        t("fx"), t("fy"), t("cx"), t("cy"), t("w"), t("h"))
    sight = None
    if cams is not None and o.cp_clicks:
        import ntpath
        cen = {c["name"]: -c["R"].T @ c["t"] for c in cl}
        pts = read_ba_points(o.ba)
        A_, B_ = [], []
        for line in open(o.cp_clicks, encoding="utf-8"):
            f_ = line.strip().split(",")
            if len(f_) >= 4 and ntpath.basename(f_[0]) in cen and f_[1] in pts:
                A_.append(cen[ntpath.basename(f_[0])]); B_.append(pts[f_[1]])
        if A_:
            sight = (torch.tensor(np.array(A_), dtype=torch.float32, device=DEV), torch.tensor(np.array(B_), dtype=torch.float32, device=DEV))
    V, F = extract(model, ck["box_lo"], ck["box_hi"], o.step, cams=cams, sight=sight, keep=out / f"{o.name or 'sdf_mesh'}_fill.npz",
                   open_boxes=[[float(v) for v in b.split(",")] for b in o.open_box.split(";")] if o.open_box else None)
    print(f"mesh: {len(V)} vertices, {len(F)} faces ({time.time() - t0:.0f} s)", flush=True)
    if not o.keep_loose:
        V, F, info = drop_loose(V, F, o.min_piece, keep_points(o.keep_points))
        print(info, flush=True)
    rgb = vertex_colors(model, V)
    name = o.name or "sdf_mesh"
    write_obj(out / f"{name}.obj", V, F)
    np.save(out / f"{name}_colors.npy", rgb)
    print(f"wrote {out / (name + '.obj')}", flush=True)
    if model.bend.detach().abs().max() > 0:     # same mesh with the bend of the camera solution taken out (for Rhino)
        V2 = np.array(V, dtype=np.float64)
        with torch.no_grad():
            V2[:, 1] -= bend_y(model, torch.tensor(V2[:, 0], dtype=torch.float32, device=DEV)).cpu().numpy()
        write_obj(out / f"{name}_straight.obj", V2, F)
        np.save(out / f"{name}_straight_colors.npy", rgb)
        print(f"mirror plane offset at x 5/50/95 m: {bend_cm(model)} cm; wrote {name}_straight.obj (bend taken out)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "mesh"])
    ap.add_argument("ba"); ap.add_argument("out")
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--images", type=int, default=64); ap.add_argument("--rays", type=int, default=16)
    ap.add_argument("--coarse", type=int, default=32); ap.add_argument("--up", type=int, default=16)
    ap.add_argument("--up-steps", type=int, default=3)
    ap.add_argument("--max-side", type=float, default=800); ap.add_argument("--holdout", type=int, default=20)
    ap.add_argument("--zmin", type=float, default=4.6)
    ap.add_argument("--carve", type=int, default=16384); ap.add_argument("--ties", type=int, default=8192)
    ap.add_argument("--points", action="store_true"); ap.add_argument("--carve-frac", type=float, default=0.2)
    ap.add_argument("--trust", help="photo trust file: name<TAB>false-outside rate (from tools_photo_trust.py)")
    ap.add_argument("--carve-rays", type=int, default=8192)
    ap.add_argument("--level-every", type=int, default=700)
    ap.add_argument("--w-mask", type=float, default=0.3); ap.add_argument("--w-eik", type=float, default=0.1)
    ap.add_argument("--w-carve", type=float, default=0.1); ap.add_argument("--w-tie", type=float, default=0.5)
    ap.add_argument("--w-asym", type=float, default=0.1); ap.add_argument("--w-cp", type=float, default=2.0)
    ap.add_argument("--smooth-robust", type=float, default=0.0, help="0 = squared differences of the normals; else the size of a normal difference from which on the pull is constant (0.1)")
    ap.add_argument("--smooth-r", default="0.05,0.15", help="with --smooth-robust: distance between the two places, m")
    ap.add_argument("--w-smooth", type=float, default=0.05); ap.add_argument("--asym-start", type=int, default=4000)
    ap.add_argument("--w-free", type=float, default=0.1); ap.add_argument("--free", type=int, default=16384)
    ap.add_argument("--tie-scale", type=float, default=0.15)
    ap.add_argument("--w-solid", type=float, default=0.1); ap.add_argument("--solid", type=int, default=8192)
    ap.add_argument("--solid-below", type=float, default=7.0); ap.add_argument("--solid-start", type=int, default=1000)
    ap.add_argument("--flat", action="append", help="control point ids of a flat clear deck, e.g. 2,23,44,45,46,47,48,49,50,51,52")
    ap.add_argument("--w-flat", type=float, default=1.0)
    ap.add_argument("--bend", action="store_true", help="let the mirror plane bend (y = a + b x + c x^2) to follow the cameras")
    ap.add_argument("--lr-bend", type=float, default=1e-4); ap.add_argument("--bend-start", type=int, default=2000)
    ap.add_argument("--solid-every", type=int, default=200, help="refresh the enclosed lower-hull points every n steps")
    ap.add_argument("--ramp", type=int, default=500, help="steps over which a newly switched-on part reaches full learning rate")
    ap.add_argument("--pose-zero", action="store_true", help="with --init: set the photo rotations of the earlier run back to zero")
    ap.add_argument("--w-ncc", type=float, default=0.0, help="small full-size patches compared between photos at the surface (normalized correlation), weight")
    ap.add_argument("--ncc-start", type=int, default=0, help="steps after the start of the run"); ap.add_argument("--ncc-ramp", type=int, default=300); ap.add_argument("--ncc-every", type=int, default=500)
    ap.add_argument("--ncc-grid", type=float, default=0.2); ap.add_argument("--ncc-best", type=int, default=4); ap.add_argument("--ncc-wide", type=float, default=0.33); ap.add_argument("--ncc-cache", default="")
    ap.add_argument("--pose", action="store_true", help="learn a small rotation per photo (camera pose correction)")
    ap.add_argument("--pose-start", type=int, default=3000); ap.add_argument("--pose-max", type=float, default=0.004, help="radians")
    ap.add_argument("--lr-pose", type=float, default=5e-3)
    ap.add_argument("--w-fair", type=float, default=0.0, help="fairness weight (0 = off)"); ap.add_argument("--fair", type=int, default=1024)
    ap.add_argument("--fair-h", type=float, default=1.0, help="metres (probe spans 3h)"); ap.add_argument("--fair-c", type=float, default=0.1, help="metres")
    ap.add_argument("--fair-start", type=int, default=6000)
    ap.add_argument("--fair-axes", default="x", help="batten directions: x (along the ship) or xyz (also vertical and across)")
    ap.add_argument("--grow-geo", default="", help="with --init: r_min,log2T[,finer levels]: bigger tables for the fine levels of the shape, e.g. 700,22,4096")
    ap.add_argument("--grow-col", default="", help="the same for the colours, e.g. 400,22,2048,4096")
    ap.add_argument("--ema-start", type=float, default=1.0, help="average the weights from this fraction of the run (1 = off)")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--lean", action="store_true", help="save 3.5 GB of graphics memory: colours only on the ship, pixel lists as runs, averaged weights in main memory (every --ema-every steps), fused optimizer")
    ap.add_argument("--ema-every", type=int, default=10)
    ap.add_argument("--tie-floor", type=float, default=0.0, help="tie precision (m) = floor + gain x estimate; BA12: 0.14 and 0.9")
    ap.add_argument("--tie-gain", type=float, default=1.0)
    ap.add_argument("--ties-npz", help="surface points (npz X, eff) from tools_tie_planes.py: they pull the surface instead of the BA's raw "
                    "ties, each weighted by its own error; the raw ties still give the lines of sight")
    ap.add_argument("--tie-ref", type=float, default=0.05, help="m: with --ties-npz, points known to this or better get full weight")
    ap.add_argument("--tie-fade", type=float, default=1.0, help="tie pull falls to this fraction over the second half")
    ap.add_argument("--w-vis", type=float, default=0.0, help="line of sight: air no photo sees must be solid (0 = off)")
    ap.add_argument("--vis", type=int, default=8192); ap.add_argument("--vis-start", type=int, default=3000)
    ap.add_argument("--vis-every", type=int, default=1000); ap.add_argument("--vis-step", type=float, default=0.25)
    ap.add_argument("--vis-near", type=float, default=3.0, help="air further than this (m) from the surface counts as seen")
    ap.add_argument("--vis-grow", type=float, default=0.5, help="seen air grows this far (m) into the air around it")
    ap.add_argument("--free-solid", type=float, default=0.0, help="drop free-space lines crossing more solid than this (m); 0 = keep all")
    ap.add_argument("--drop-tie-scenes", help="comma list of photo name prefixes: ties seen only by these photos are not used")
    ap.add_argument("--no-vis-fill", action="store_true", help="mesh: keep air that no photo sees")
    ap.add_argument("--open-box", default="", help="mesh: x0,x1,y0,y1,z0,z1;... boxes (recesses) where air that no photo sees is not filled")
    ap.add_argument("--prior", help="solid prior grid (.npz: grid, org, step) that the shape always contains")
    ap.add_argument("--w-camair", type=float, default=0.0, help="on-board cameras outside the prior: air around them (0 = off)")
    ap.add_argument("--camair-r", type=float, default=0.5, help="metres")
    ap.add_argument("--sight-npz", help="checked lines of sight (X, photo, m, names): nothing solid may stand in them, see Sight")
    ap.add_argument("--w-sight", type=float, default=1.0); ap.add_argument("--sight-n", type=int, default=6144); ap.add_argument("--sight-every", type=int, default=250)
    ap.add_argument("--sight-margin", type=float, default=0.005, help="how far a checked line of sight must stay clear of anything solid, m"); ap.add_argument("--sight-graze", type=float, default=0.04)
    ap.add_argument("--air-local", type=float, default=0.0, help="open space and lines of sight change only detail in cells up to this size, m, see local_only (0 = everything)")
    ap.add_argument("--tie-l1", type=float, default=0.0, help="the points' pull is full from about this distance on, m (0 = grows with the distance as before)")
    ap.add_argument("--tie-dead", type=float, default=0.0, help="m: a point does not pull while the surface lies within this distance (or half its own error, if that is less)")
    ap.add_argument("--w-tie-patch", type=float, default=0.0, help="weight of the mean distance of the tight points in patches of --tie-patch m (0 = off)"); ap.add_argument("--tie-patch", type=float, default=0.35); ap.add_argument("--tie-patches", type=int, default=2048)
    ap.add_argument("--stop-at", type=int, default=0, help="for tests: stop at this step, everything else as if it went on to --iters")
    ap.add_argument("--air-points", type=float, default=0.0, help="surface points (--ties-npz) known to this many metres overrule the open cells around them, see Tight (0 = off)")
    ap.add_argument("--air-erode", type=int, default=0, help="only open cells with this many open cells all round them count")
    ap.add_argument("--air-jitter", type=float, default=1.0, help="places tried in an open cell: this share of its width around the middle (a wall may run through the rest)")
    ap.add_argument("--air-margin", type=float, default=0.1, help="m: the surface stays this far from the places tried in open cells")
    ap.add_argument("--w-deckair", type=float, default=1.0, help="deck air from the prior file must stay empty (0 = off)")
    ap.add_argument("--deckair", type=int, default=4096, help="deck air samples per step")
    ap.add_argument("--air-near", type=float, default=0.0, help="m: take the open-space samples only from cells with the surface nearer than this (0 = anywhere)")
    ap.add_argument("--w-track", type=float, default=0.0, help="prior tracking: near the prior's surface the network "
                    "itself must be at least as solid as the prior, so photos can lift it (0 = off)")
    ap.add_argument("--track", type=int, default=4096, help="prior tracking samples per step")
    ap.add_argument("--track-in", type=float, default=1.0, help="tracking band: from this far (m) inside the prior")
    ap.add_argument("--track-out", type=float, default=0.3, help="... to this far (m) outside it")
    ap.add_argument("--track-gap", type=float, default=0.02, help="network surface at least this far (m) outside the prior's")
    ap.add_argument("--prior-mesh", help="mesh: use this prior file (for a run trained without one)")
    ap.add_argument("--cp-exclude", help="comma list of control point numbers not to pull the surface onto")
    ap.add_argument("--gpu-frac", type=float, default=0.0, help="cap this process at this share of GPU memory (0 = no cap)")
    ap.add_argument("--mirror-eps", type=float, default=0.0, help="smooth mirror: |y| -> sqrt(y^2+e^2)-e, e in metres (0 = |y|)")
    ap.add_argument("--axes", help="plane-direction grid (.npz: lab, org, step, dirs) from work-rs-data2/usermodel/um_axes.py")
    ap.add_argument("--w-axis", type=float, default=0.0, help="plane directions: pull normals onto the direction of the "
                    "user's flat face nearby (0 = off)")
    ap.add_argument("--axis-cone", default="15,30", help="degrees: full weight up to the first, none from the second")
    ap.add_argument("--axis-start", type=int, default=2000); ap.add_argument("--axis-n", type=int, default=4096)
    ap.add_argument("--points-extra", help="CSV with x,y,z columns: automatic control points (tools_auto_points.py)")
    ap.add_argument("--sym-fix", help="npz grid (xs, zs, delta): centre offset of the outer surfaces; ties and unpaired control "
                    "points move sideways by -delta (give --points-extra already fixed: scratchpad symfix_points.py)")
    ap.add_argument("--sym-zone", help="x0,x1,z0,z1,ymin (BA m): no asymmetric correction there (mirror-symmetric hull)")
    ap.add_argument("--w-cpx", type=float, default=0.0, help="weight of the automatic control points (0 = off)")
    ap.add_argument("--extra-holdout", type=int, default=0, help="leave automatic points with index %% k == 0 out (0 = use all)")
    ap.add_argument("--cpx-patch", type=float, default=0.0, help="m: a disc of this radius around each automatic point, in the "
                    "surface plane there, must lie on the surface too (no narrow bumps; 0 = off)")
    ap.add_argument("--w-cpx-patch", type=float, default=1.0, help="weight of the --cpx-patch term")
    ap.add_argument("--cpx-patch-h", type=float, default=0.3, help="m: the patch plane's normal is taken from the field over +-h")
    ap.add_argument("--cpx-patch-k", type=int, default=4, help="patch samples per point and step")
    ap.add_argument("--cpx-patch-start", type=int, default=2000, help="step from which the patch term counts")
    ap.add_argument("--cpx-patch-cos", type=float, default=0.0, help="keep only disc samples whose field normal is within "
                    "acos(this) of the point's normal (stays on the point's face for larger discs; 0 = keep all)")
    ap.add_argument("--cpx-patch-maxoff", type=float, default=0.25, help="m: with --cpx-patch-cos, also drop disc samples "
                    "farther than this from any surface")
    ap.add_argument("--cpx-patch-outer", type=float, default=0.0, help="m: also a ring from --cpx-patch out to this radius "
                    "(0 = off), with its own samples, weight and face gate")
    ap.add_argument("--cpx-patch-outer-k", type=int, default=8, help="outer ring samples per point and step")
    ap.add_argument("--w-cpx-patch-outer", type=float, default=1.0, help="weight of the outer ring term")
    ap.add_argument("--cpx-patch-outer-cos", type=float, default=0.9, help="outer ring face gate (see --cpx-patch-cos)")
    ap.add_argument("--cpx-patch-outer-maxoff", type=float, default=0.12, help="m: outer ring samples farther than this from "
                    "any surface are dropped (a recess or another wall behind it, not this face)")
    ap.add_argument("--mask-erode", type=float, default=0.0, help="shrink every mask by this many full-res pixels (0 = as made)")
    ap.add_argument("--mask-dir", default="", help="folder next to dense/ with ship masks that end at the ship's edge and have unknown areas (160): tools_ship_masks_tight.py, tools_ship_masks_agree.py")
    ap.add_argument("--dist-map", default="", help="a,b in metres, with --init of a run whose distances have shrunk near the surface (analysis/ship_distance_scale.py): 0.2,0.09 for run 37")
    ap.add_argument("--up-base", type=int, default=64)
    ap.add_argument("--mask-erode-file", help="per-photo mask growth (name<TAB>offset px) to undo; photos not listed use --mask-erode")
    ap.add_argument("--cp-solid", help="comma list of control points on the outside of a solid body: the segment from each to "
                    "the nearest solid of --prior (within 1.5 m) must be solid (else the field may just touch zero there)")
    ap.add_argument("--w-cp-solid", type=float, default=2.0, help="weight of the --cp-solid term")
    ap.add_argument("--cp-solid-margin", type=float, default=0.08, help="m: solid from this far inside the point")
    ap.add_argument("--cp-solid-n", type=int, default=64, help="samples per point and step")
    ap.add_argument("--cp-solid-start", type=int, default=2000, help="step from which the --cp-solid term counts")
    ap.add_argument("--cp-air", help="comma list of control points with a near-zero 'fog' wall in front: their sight lines "
                    "must be air from --cp-air-margin to --cp-air-len before the point (needs --w-cpfree > 0)")
    ap.add_argument("--w-cp-air", type=float, default=2.0, help="weight of the --cp-air term")
    ap.add_argument("--cp-air-margin", type=float, default=0.03, help="m before the point where the air starts")
    ap.add_argument("--cp-air-len", type=float, default=0.4, help="m before the point where the air check ends")
    ap.add_argument("--cp-air-slope", type=float, default=0.2, help="field at least slope * distance (m/m)")
    ap.add_argument("--cp-air-n", type=int, default=256, help="samples per step (spread evenly over the listed points)")
    ap.add_argument("--cp-air-start", type=int, default=2000, help="step from which the --cp-air term counts")
    ap.add_argument("--w-cpfree", type=float, default=0.0, help="weight: lines of sight to control points and automatic points are empty (0 = off)")
    ap.add_argument("--cpfree-n", type=int, default=8192, help="line-of-sight samples per step")
    ap.add_argument("--cpfree-margin", type=float, default=0.06, help="empty up to this far before the point (m, divided by the sine of the viewing angle)")
    ap.add_argument("--cp-clicks", default="work-rs-data2/points_tool/clicks_manual.csv",
                    help="mesh: control point clicks (image path, point, u, v); the air between each camera and the points it "
                    "shows counts as seen, so the mesh fill keeps it open ('' = off)")
    ap.add_argument("--sides", help="x0,x1,z0,z1[;x0,x1,z0,z1...] (BA m): zones where port and starboard have their own fine detail "
                    "(recesses, cranes, boats that differ per side); elsewhere the fine detail is mirrored")
    ap.add_argument("--init", help="model.pt of an earlier run with the same photos to go on from (with --start-at)")
    ap.add_argument("--start-at", type=int, default=0, help="step number to go on at: parts that start later than this still start then")
    ap.add_argument("--lr-scale", type=float, default=1.0, help="all learning rates times this")
    ap.add_argument("--step", type=float, default=0.1); ap.add_argument("--name")
    ap.add_argument("--keep-loose", action="store_true"); ap.add_argument("--min-piece", type=float, default=0.02)
    ap.add_argument("--keep-points", default="auto", help="loose pieces that these checked points lie on are kept too (auto = ship-points/dense2; none = only by size)")
    ap.add_argument("--cp-override", help="CSV point,x,y,z (BA m): control points that replace or add to ba-points.csv "
                    "(mesh: taken from the run's model.pt when not given)")
    ap.add_argument("--deck-photos", help="photos that show decks: name<TAB>zones (comma list; work-rs-data2/shipsdf/deck_photos_prep.py)")
    ap.add_argument("--deck-zones", default="work-rs-data2/shipsdf/deck_zones_ba12.json", help="deck boxes (BA m): {zone: [x0, x1, |y| max, z0, z1]}")
    ap.add_argument("--deck-rays", type=int, default=256, help="extra rays per step on the decks of the marked photos (colour loss only)")
    ap.add_argument("--w-deck-photo", type=float, default=3.0, help="deck hits of marked photos count 1 + this x steepness")
    ap.add_argument("--w-deck-other", type=float, default=0.3, help="deck hits of photos not marked for that deck count this much")
    ap.add_argument("--deck-up", type=float, default=0.8, help="a hit is on a deck where the surface normal's z is above this")
    ap.add_argument("--deck-start", type=int, default=2000, help="step from which the deck rays and weights count (ramped)")
    ap.add_argument("--s-floor", default="", help="a,b: surface sharpness (inv_s, per metre) at least a at the start, rising to b at 80 %% of the run; use more --up-steps with it")
    ap.add_argument("--through", default="", help="npz of tools_ship_through.py: pixels that show the background straight through the ship")
    ap.add_argument("--through-rays", type=int, default=192, help="rays per step through such pixels (outline loss: nothing may stand there)")
    ap.add_argument("--through-held", default="", help="beginnings of photo names (a,b,...) whose see-through pixels are kept for the check")
    ap.add_argument("--zone-pool", help="npz of tools_shipsdf_zones.py: full-size pixels of the detailed areas (recesses, stern, decks)")
    ap.add_argument("--zone-rays", type=int, default=0, help="extra rays per step from the --zone-pool (colour loss only)")
    ap.add_argument("--w-zone", type=float, default=1.0, help="an extra ray of the --zone-pool counts this many times an ordinary one")
    ap.add_argument("--cam-override", help="json {photo name: {R, t (world->camera, BA m), fx, fy, cx, cy (full-res px), "
                    "tex_exclude: [polygons, full-res px]}}: camera poses that replace the BA's, e.g. "
                    "work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json (on-deck photos the BA solved as telephoto); "
                    "no training rays from the tex_exclude polygons (mesh: taken from the run's model.pt when not given)")
    o = ap.parse_args()
    global CP_OVERRIDE, CAM_OVERRIDE, THROUGH, LEAN
    if o.cmd == "train" and o.through:
        THROUGH = dict(file=o.through, held=[h for h in o.through_held.split(",") if h])
    if o.cp_override:
        CP_OVERRIDE = load_cp_override(o.cp_override)
        print(f"control points from {o.cp_override}: {', '.join(k.split()[-1] for k in CP_OVERRIDE)}", flush=True)
    if o.cam_override:
        CAM_OVERRIDE = json.load(open(o.cam_override, encoding="utf-8"))
        print(f"camera poses from {o.cam_override}: " + "; ".join(
            f"{n[:50]} {e.get('focal_mm_eq')} mm-eq at {e.get('camera')} (BA {e.get('ba_focal_mm_eq')} mm-eq at {e.get('ba_camera')})"
            for n, e in CAM_OVERRIDE.items()), flush=True)
    LEAN = getattr(o, "lean", False)
    train(o) if o.cmd == "train" else mesh(o)


if __name__ == "__main__":
    main()
