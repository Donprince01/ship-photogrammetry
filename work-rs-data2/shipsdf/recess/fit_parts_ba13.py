"""Carry the parts that were measured for run31 (old cameras) over to the new cameras (control-mesh-ba13) by fitting each one to
its edges in all photos (tools_fit_part.py), started from the local move of the ship (analysis/ship_frame_shift.py).

usage: PYTHONPATH=. python work-rs-data2/shipsdf/recess/fit_parts_ba13.py [part,part...] [--sheets folder] [--no-blocker]
writes work-rs-data2/shipsdf/recess/parts_ba13.json: part -> centre c0 and the nine numbers of tools_fit_part.Result"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).parent), "analysis"]
from tools_fit_part import Fitter, box_edges, Result  # noqa: E402
from ship_frame_shift import Shift  # noqa: E402
import stowed_objects as SO, rope_guides as RG, compass_deck as CD, compass_frame as CF, aft_deck_objects as AD  # noqa: E402

OUT = Path("work-rs-data2/shipsdf/recess/parts_ba13.json"); SIDE = {1: np.array([0, 1.0, 0]), -1: np.array([0, -1.0, 0])}


def boxes_of(build):
    """corner arrays of every hexahedron a builder adds to a Part"""
    got = []; org = SO.Part.hexa
    SO.Part.hexa = lambda self, c: (got.append((self.name, np.array(c, float))), org(self, c))[1]
    try: build()
    finally: SO.Part.hexa = org
    return got


def coarse(P, L=.26):
    """a dense centreline thinned to pieces of about L metres"""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, s[-1], max(2, int(round(s[-1] / L)) + 1)); return np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)


def pack(cs):
    E, N = zip(*[box_edges(c) for c in cs]); return np.concatenate(E), np.concatenate(N)


def catalogue():
    """part -> dict(segs, normals, tubes, free, view, ...) in the old frame"""
    c = {}
    V = np.array([[x, s * 9.1 + 0.0, z] for s in (1, -1) for x in np.arange(27, 41, .1) for z in (9.9, 10.1, 10.3)] + [[x, 8.5, z] for x in np.arange(30, 36.6, .1) for z in (13.1, 13.2, 14.95, 15.2)])      # stand-in walls for stowed_objects.build
    bx = boxes_of(lambda: SO.build(V)); by = {}
    for n, b in bx: by.setdefault(n, []).append(b)
    for s, nm in ((1, "port"), (-1, "stbd")): E, N = pack(by[f"{nm}_mobimar_arm"]); c[f"{nm}_arm"] = dict(segs=E, normals=N, free="dx dy dz sx sz wy", view=(SIDE[s], 62))
    E, N = pack(by["port_gangway"] + by["port_gangway_platform"]); c["gangway"] = dict(segs=E, normals=N, free="dx dy dz sx", view=(SIDE[1], 60))
    for s, nm in ((-1, "stbd"), (1, "port")): p = {n: (P, r) for n, P, r in RG.paths(s)}; c[f"{nm}_rope_guide"] = dict(tubes=[(coarse(P), r) for P, r in p.values()], free="dx dy dz sx sz wy", view=(SIDE[s] + [0, 0, .15], 75), min_px=12)
    a, r = CD.G["aft"], CD.G["rake"]; q = np.zeros((2, 2, 2, 3))
    for j, z in enumerate((CD.DECK, CD.ROOF)):
        for k, y in enumerate((-a["hw"], a["hw"])): q[0, j, k] = (a["x"][0], y, z); q[1, j, k] = ((r["foot_x"], r["top_x"])[j], y, z)
    d = CD.G["door"]; E, N = box_edges(q); fx = lambda z: r["foot_x"] + (z - CD.DECK) / (CD.ROOF - CD.DECK) * (r["top_x"] - r["foot_x"]); nf = np.array([.84, 0, .54]); D = [((fx(CD.DECK), s * d["hw"], CD.DECK), (fx(d["top"]), s * d["hw"], d["top"])) for s in (-1, 1)] + [((fx(d["top"]), -d["hw"], d["top"]), (fx(d["top"]), d["hw"], d["top"]))]
    low = np.array([(e[0][2] + e[1][2]) / 2 < CD.DECK + .05 for e in E]); c["compass_house"] = dict(segs=np.concatenate([E[~low], np.array(D)]), normals=np.concatenate([N[~low], np.tile(nf, (3, 2, 1))]), free="dx dy dz sx sy", view=None, top=18, min_px=12)
    m = [CF_box(*b[1:]) for b in CF.members() if not b[0].startswith(("walkway", "radar_unit", "radar_antenna"))]; E, N = pack(m); c["compass_frame"] = dict(segs=E, normals=N, free="dx dy dz", view=None, top=18, min_px=12)
    bt = boxes_of(AD.cradle); E, N = pack([b for _, b in bt]); c["boat_cradle"] = dict(segs=E, normals=N, free="dx dy dz sx sz", view=None, top=14, min_px=14)
    _, secs, hx = AD.boat(); secs = np.array(secs); sg = [(secs[i][k], secs[i + 1][k]) for i in range(len(secs) - 1) for k in (0, 1, 3, 4)] + [(secs[0][k], secs[0][(k + 1) % 5]) for k in range(5)]; E, N = pack(hx[:1]); c["boat"] = dict(segs=np.concatenate([np.array(sg), E]), normals=np.concatenate([np.zeros((len(sg), 2, 3)), N]), free="dx dy dz sx sz", view=None, top=14, min_px=14)
    return c


def CF_box(a, b, w, h):
    got = boxes_of(lambda: CF.beam(CF.Part("x", (0, 0, 0)), a, b, w, h)); return got[0][1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("parts", nargs="?"); ap.add_argument("--sheets"); ap.add_argument("--no-blocker", action="store_true"); ap.add_argument("--blocker", default="work-rs-data2/shipsdf/run31"); ap.add_argument("--dry", action="store_true"); o = ap.parse_args(); t0 = time.time(); bl = None; S = Shift("work-rs-data2/shipsdf/run32_inputs/shift_run31_ba13.npz")
    if not o.no_blocker:
        from ship_edges import Outer
        net = Outer(o.blocker); old = "run31" in o.blocker; mv = np.array([-.10, 0, -.02]); bl = lambda Q: net.sdf(np.asarray(Q) - (mv if old else 0))
    F = Fitter(blocker=bl); cat = catalogue(); out = json.load(open(OUT, encoding="utf-8")) if OUT.exists() else {}
    for nm in (o.parts.split(",") if o.parts else cat):
        k = dict(cat[nm]); P = np.concatenate([np.asarray(k["segs"]).reshape(-1, 3)] if "segs" in k else [q for q, _ in k["tubes"]]); sd = np.sign(P[:, 1].mean()) if abs(P[:, 1].mean()) > 3 else 0; m, inf = S.fit(P, 1.2, sel=(lambda Q: sd * Q[:, 1] > 2) if sd else None); d = np.median(m, 0); r = F.fit(nm, start=dict(dx=float(d[0]), dy=float(d[1]), dz=float(d[2])), **k)
        print(r.report); print("     start", np.round(100 * d, 1), f"from {inf['n']} details;", ", ".join(f"{n[:16]} {v}" + ("" if w > .3 else " (out)") for (n, v), w in zip(r.per, r.pw)) if getattr(r, "per", None) else "", flush=True)
        if getattr(r, "per", None): out[nm] = dict(c0=r.c0.tolist(), p=r.p, photos=r.used, hit=r.hit, err_cm=r.err_cm, sure={a: 100 * b for a, b in r.sure.items()})
        if o.sheets and r.n: F.sheet(r, Path(o.sheets) / f"{nm}.jpg", before=False)
    if not o.dry: json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1); print(f"wrote {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__": main()
