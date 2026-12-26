"""Starboard boat bay on the towing deck as closed parts: the DREGGEN knuckle-boom crane and the work boat BSL-269 on its
cradle (2026-12-20). The network's
blob around them is cut away (cut boxes below, added to the carve file by --carve-out) and these parts go in instead.

Sources (BA12 frame, metres, y < 0 = starboard):
  - DREGGEN boom, load plate "SWL 15T-15M 6T-20M". Lettering and name plate triangulated in Lippujuhlan_11,
    Ulkovartiolaiva and user_stbd_side (residuals <= 2 px): outer face y -8.60, both on it. Rays on that plane in the
    sharp Ulkovartiolaiva photo: top 14.13 (x 23.5) -> 14.33 (x 33.8), bottom 12.62 -> 12.67, raised root head top
    14.83 at x 22.0, tail behind the column x 19.3, tip hinge x 34.6. Network sections: 1.5 m wide (y -8.6 .. -7.1).
    Layout as the Dreggen DKF 100 drawing in the Normand Pacific handbook (p15): column, slewing king, main boom with
    the luffing cylinder under it, outer boom folded back under the main boom; sizes from the photos.
  - Column x ~19.4-21.2, luffing cylinder from (21.1, z 9.7) to the boom underside near x 24.5, folded outer boom down
    to (27.2, z 10.3), its sheaves near (30.9, z 10.9) (rays in Ulkovartiolaiva).
  - Boat: Maritime Partner Weedo 910 (LOA 9.1, beam 2.8). The blue hull ends aft at x 24.4-24.8 in both the starboard
    photos and the port photo commons_UVL_Turva; transom aft with the ducted propeller (user photo 6), low rounded
    cabin forward with a radome (user photo 7). Hull top 12.53 at the transom (UVL), starboard side y ~-6.75.
  - Cradle: tall white frame from the main deck (user photo 6), posts and braces.

usage: PYTHONPATH=. python work-rs-data2/shipsdf/recess/aft_deck_objects.py stats
       PYTHONPATH=. python work-rs-data2/shipsdf/recess/aft_deck_objects.py draw          (poly string for tri_tool draw)
       PYTHONPATH=. python work-rs-data2/shipsdf/recess/aft_deck_objects.py carve <in.npz> <out.npz>"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from stowed_objects import Part, grid_quad, grid_tri  # noqa: E402

DECK = 7.47
G = dict(
    boom=dict(x=(19.3, 34.9), y_out=-8.60, w=1.50, bot=12.63, top=14.20, slope=0.009, x0=22.0,
              tail_x=20.7, tail_top=13.55, tail_bot=12.90, head=dict(x=(20.7, 22.9), top=14.83)),
    tip=dict(x=(33.9, 35.1), z=(12.70, 14.75)),
    # pedestal: x edges 18.8 / 21.26 by rays in Ulkovartiolaiva; A-shaped across the ship in user_aftdeck_fwd
    # (y -9.0 .. -5.95 at the deck, -8.3 .. -6.9 under the slewing ring)
    column=dict(x=(18.90, 21.25), y_base=(-9.00, -5.95), y_top=(-8.30, -6.90), z=(DECK, 11.45)),
    king=dict(x=(19.25, 21.75), y=(-8.60, -6.90), z=(11.45, 12.70)),
    luff=dict(a=(21.1, -7.85, 9.70), b=(24.9, -7.85, 12.60), d=0.45),
    outer=dict(a=(34.3, -7.85, 13.20), b=(27.3, -7.85, 10.40), w=0.80, h=0.90),
    jib=dict(a=(33.6, -7.85, 12.30), b=(30.4, -7.85, 10.60), w=0.60, h=0.45),
    # boat: transom 24.4-24.8 (both sides), stem ~33.5 (rays in Ulkovartiolaiva + Lippujuhlan); high port view
    # (web_reuters): wheelhouse forward x ~30.9-33.3, its aft part up to ~14.6, open cockpit aft with a low console
    boat=dict(transom_x=24.75, loa=9.0, beam=2.8, yc=-5.50, sheer=(12.55, 12.85), keel=(11.15, 11.05),
              # wheelhouse ~64-92 % of LOA from the transom (Weedo TUG 910 video), tapering forward with the hull
              cabin=dict(x=(30.8, 32.9), w=(2.1, 1.5), top=(14.38, 14.30), rake=0.3), radome=dict(x=31.3, r=0.24, h=0.26),
              console=dict(x=(27.3, 28.3), w=1.0, top=13.3), nozzle=dict(x=(25.0, 25.6), z=10.80, r=(0.45, 0.37))),
    # cradle frames (UVL posts ~26.2 / 28.1 / 30.5, top ~11.4): aft frame on the towing deck, the others stand on
    # the paravane-recess roof (z 9.87) on the outboard side
    cradle=dict(x=(26.2, 28.1, 30.5), hw=0.85, top=11.40, beam_z=11.0, floor=9.87, floor_from=27.2, floor_y=-5.71,
                post=0.12),
    # network blob removal: stops at the superstructure (aft edge of its stbd wall x 34.9, deck top 13.1; aft face
    # x ~31-34 inboard of y -4.3; inboard deck z ~12.3), keeps the towing deck, bulwark and paravane-recess roof
    cut=[dict(x=(18.9, 27.1), y=(-8.42, -3.60), z=(7.62, 15.90)),
         dict(x=(18.9, 27.1), y=(-8.95, -8.42), z=(9.00, 15.90)),
         dict(x=(27.1, 34.8), y=(-8.95, -4.30), z=(9.95, 15.90)),
         dict(x=(27.1, 31.0), y=(-6.25, -4.30), z=(7.62, 9.95)),
         dict(x=(27.1, 34.8), y=(-4.30, -3.80), z=(12.45, 15.90)),
         dict(x=(34.8, 35.3), y=(-8.95, -6.70), z=(13.15, 15.90))],
    # bay floor = roof of the stbd paravane recess; the network left it as a loose slab (x 27-30) with a hole at
    # x ~31-32, so it is put back as a plate (top 9.90: cradle feet ~9.7-9.85 in commons_UVL_Turva)
    add=[dict(x=(27.2, 34.85), y=(-9.45, -6.00), z=(9.55, 9.90))],
)


def beam(part, a, b, w, h):
    """closed box from a to b; w across (horizontal), h up (vertical for non-vertical beams)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = (b - a) / np.linalg.norm(b - a)
    if abs(t[2]) < 0.9:
        n = np.cross(t, [0.0, 0.0, 1.0]); n /= np.linalg.norm(n); u = np.cross(n, t)
    else:
        n = np.array([1.0, 0.0, 0.0]); u = np.cross(n, t); u /= np.linalg.norm(u)
    c = np.zeros((2, 2, 2, 3))
    for i, P in enumerate((a, b)):
        for j, sj in enumerate((-0.5, 0.5)):
            for k, sk in enumerate((-0.5, 0.5)):
                c[i, j, k] = P + sj * h * u + sk * w * n
    part.hexa(c)
    return c


def box(part, x, y, z):
    c = np.zeros((2, 2, 2, 3))
    for i in range(2):
        for j in range(2):
            for k in range(2):
                c[i, j, k] = (x[i], y[k], z[j])
    part.hexa(c)
    return c


def boom_z(x, which):
    g = G["boom"]
    return g[which] + g["slope"] * (x - g["x0"])


def crane():
    g = G; bm = g["boom"]; yo, yi = bm["y_out"], bm["y_out"] + bm["w"]
    p = Part("dreggen_crane", (226, 228, 226))
    cs = []
    # tail: tapers from the full boom down to the tail end
    c = np.zeros((2, 2, 2, 3))
    for i, (x, zb, zt) in enumerate(((bm["x"][0], bm["tail_bot"], bm["tail_top"]),
                                     (bm["tail_x"], boom_z(bm["tail_x"], "bot"), boom_z(bm["tail_x"], "top")))):
        for j, z in enumerate((zb, zt)):
            for k, y in enumerate((yo, yi)):
                c[i, j, k] = (x, y, z)
    p.hexa(c); cs.append(c)
    hx = bm["head"]["x"]
    cs.append(box(p, hx, (yo, yi), (boom_z(hx[0], "bot"), bm["head"]["top"])))
    c = np.zeros((2, 2, 2, 3))
    for i, x in enumerate((hx[1], g["tip"]["x"][0])):
        for j, which in enumerate(("bot", "top")):
            for k, y in enumerate((yo, yi)):
                c[i, j, k] = (x, y, boom_z(x, which))
    p.hexa(c); cs.append(c)
    cs.append(box(p, g["tip"]["x"], (yo, yi), g["tip"]["z"]))
    col = g["column"]; c = np.zeros((2, 2, 2, 3))
    for i, x in enumerate(col["x"]):
        for j, (z, yy) in enumerate(((col["z"][0], col["y_base"]), (col["z"][1], col["y_top"]))):
            for k, y in enumerate(yy):
                c[i, j, k] = (x, y, z)
    p.hexa(c); cs.append(c)
    cs.append(box(p, g["king"]["x"], g["king"]["y"], g["king"]["z"]))
    L = g["luff"]; cs.append(beam(p, L["a"], L["b"], L["d"], L["d"]))
    o = g["outer"]; cs.append(beam(p, o["a"], o["b"], o["w"], o["h"]))
    j = g["jib"]; cs.append(beam(p, j["a"], j["b"], j["w"], j["h"]))
    return p, cs


def hull_section(s):
    """closed polygon (y, z) of the hull at fraction s of LOA from the transom: sheer stbd, chine, keel, chine, sheer port"""
    b = G["boat"]; B = b["beam"] / 2
    if s < 0.45:
        hb = B * (0.86 + 0.14 * np.sin(np.pi / 2 * s / 0.45))
    else:
        q = (s - 0.45) / 0.55
        hb = B * np.sqrt(max(1 - q ** 2.2, 0.0))
    hb = max(hb, 0.04)
    zs = b["sheer"][0] + (b["sheer"][1] - b["sheer"][0]) * s ** 1.6
    if s < 0.6:
        zk = b["keel"][0] + (b["keel"][1] - b["keel"][0]) * s / 0.6
    else:
        q = (s - 0.6) / 0.4
        zk = b["keel"][1] + (zs - 0.25 - b["keel"][1]) * q ** 2.0
    zc = zk + 0.42 * (zs - zk)
    yc = b["yc"]
    return [(yc - hb, zs), (yc - 0.82 * hb, zc), (yc, zk), (yc + 0.82 * hb, zc), (yc + hb, zs)]


def boat():
    b = G["boat"]; hull = Part("boat_BSL269_hull", (28, 74, 168)); cab = Part("boat_BSL269_cabin", (36, 92, 184))
    top = Part("boat_BSL269_gear", (232, 232, 230))
    S = np.r_[np.linspace(0, 0.9, 19), np.linspace(0.92, 0.985, 4)]
    secs = []
    for s in S:
        x = b["transom_x"] + s * b["loa"]
        secs.append([np.array([x, y, z]) for y, z in hull_section(s)])
    ctr_all = np.mean([p for sec in secs for p in sec], 0)
    m = len(secs[0])
    for a, c in zip(secs[:-1], secs[1:]):
        ctr = (np.mean(a, 0) + np.mean(c, 0)) / 2
        for k in range(m):
            k2 = (k + 1) % m
            hull.add(*grid_quad(a[k], c[k], a[k2], c[k2]), ctr)
    for sec in (secs[0], secs[-1]):
        cc = np.mean(sec, 0)
        for k in range(m):
            hull.add(*grid_tri(cc, sec[k], sec[(k + 1) % m]), cc + (ctr_all - cc) * 0.01 if False else ctr_all)
    # wheelhouse: raked front, slightly narrower roof, roof a little lower at the front
    cb = b["cabin"]; s0 = (cb["x"][0] - b["transom_x"]) / b["loa"]
    z0 = b["sheer"][0] + (b["sheer"][1] - b["sheer"][0]) * s0 ** 1.6 - 0.05
    c = np.zeros((2, 2, 2, 3))
    for i, (xb, xt, zt, wb) in enumerate(((cb["x"][0], cb["x"][0] + 0.05, cb["top"][0], cb["w"][0] / 2),
                                          (cb["x"][1], cb["x"][1] - cb["rake"], cb["top"][1], cb["w"][1] / 2))):
        for j, (z, hw, xx) in enumerate(((z0, wb, xb), (zt, wb - 0.07, xt))):
            for k, sgn in enumerate((-1, 1)):
                c[i, j, k] = (xx, b["yc"] + sgn * hw, z)
    cab.hexa(c); hx = [c.copy()]
    r = b["radome"]; zt = cb["top"][0] - 0.05
    hx.append(box(top, (r["x"] - r["r"], r["x"] + r["r"]), (b["yc"] - r["r"], b["yc"] + r["r"]), (zt, zt + r["h"])))
    k = b["console"]
    hx.append(box(cab, k["x"], (b["yc"] - k["w"] / 2, b["yc"] + k["w"] / 2), (b["sheer"][0] - 0.3, k["top"])))
    # ducted propeller under the stern: octagonal ring around the x axis
    nz = b["nozzle"]; ro, ri = nz["r"]; dk = Part("boat_BSL269_nozzle", (150, 150, 150))
    for q in range(8):
        t0, t1 = 2 * np.pi * q / 8, 2 * np.pi * (q + 1) / 8
        c = np.zeros((2, 2, 2, 3))
        for i, x in enumerate(nz["x"]):
            for j, t in enumerate((t0, t1)):
                for kk, rr in enumerate((ro, ri)):
                    c[i, j, kk] = (x, b["yc"] + rr * np.cos(t), nz["z"] + rr * np.sin(t))
        dk.hexa(c); hx.append(c.copy())
    return [hull, cab, top, dk], secs, hx


def cradle():
    cr = G["cradle"]; b = G["boat"]; p = Part("boat_cradle", (236, 236, 234)); yc = b["yc"]; cs = []

    def bm(*a):
        cs.append(beam(*a))

    def foot(x, y):
        return cr["floor"] if x > cr["floor_from"] and y < cr["floor_y"] else DECK

    for x in cr["x"]:
        for s in (-1, 1):
            y = yc + s * cr["hw"]
            bm(p, (x, y, foot(x, y)), (x, y, cr["top"]), cr["post"], cr["post"])
        bm(p, (x, yc - cr["hw"], cr["beam_z"]), (x, yc + cr["hw"], cr["beam_z"]), 0.14, 0.14)
    x0 = cr["x"][0]
    bm(p, (x0, yc - cr["hw"], DECK + 0.15), (x0, yc + cr["hw"], cr["beam_z"] - 0.1), 0.08, 0.08)   # X in the aft frame
    bm(p, (x0, yc + cr["hw"], DECK + 0.15), (x0, yc - cr["hw"], cr["beam_z"] - 0.1), 0.08, 0.08)
    for s in (-1, 1):
        y = yc + s * cr["hw"]
        bm(p, (cr["x"][0], y, cr["beam_z"]), (cr["x"][-1], y, cr["beam_z"]), 0.12, 0.12)
    return p, cs


def parts():
    c, _ = crane(); bt, _, _ = boat()
    return [c] + bt + [cradle()[0]]


def edges():
    segs = []
    _, cs = crane(); _, secs, hx = boat(); cs = cs + hx + cradle()[1]
    for c in cs:
        for j in range(2):
            for k in range(2):
                segs.append((c[0, j, k], c[1, j, k]))
        for i in range(2):
            segs += [(c[i, 0, 0], c[i, 0, 1]), (c[i, 0, 1], c[i, 1, 1]), (c[i, 1, 1], c[i, 1, 0]), (c[i, 1, 0], c[i, 0, 0])]
    for sec in secs[::3] + [secs[-1]]:
        segs += [(sec[k], sec[(k + 1) % len(sec)]) for k in range(len(sec))]
    for k in range(len(secs[0])):
        segs += [(a[k], c[k]) for a, c in zip(secs[:-1], secs[1:])]
    return segs


def carve(inp, out):
    """append the cut boxes (kind 0) to a carve npz"""
    z = dict(np.load(inp, allow_pickle=True)); n = int(z["n"]); step = 0.04
    for kind, cbx in [(0, c) for c in G["cut"]] + [(1, c) for c in G.get("add", [])]:
        lo = np.array([cbx["x"][0], cbx["y"][0], cbx["z"][0]]); hi = np.array([cbx["x"][1], cbx["y"][1], cbx["z"][1]])
        lo_g = lo - 0.2; dims = np.ceil((hi + 0.2 - lo_g) / step).astype(int) + 1
        ax = [lo_g[i] + step * np.arange(dims[i]) for i in range(3)]
        X, Y, Z = np.meshgrid(*ax, indexing="ij")
        d = np.maximum.reduce([lo[0] - X, X - hi[0], lo[1] - Y, Y - hi[1], lo[2] - Z, Z - hi[2]])
        z[f"grid_{n}"] = d.astype(np.float16); z[f"org_{n}"] = lo_g.astype(np.float32); z[f"step_{n}"] = np.float32(step)
        z[f"kind_{n}"] = np.int32(kind); n += 1
        print("cut box" if kind == 0 else "add box", np.round(lo, 2), np.round(hi, 2), "grid", dims)
    z["n"] = np.int32(n)
    z["info"] = np.array(str(z["info"]) + "; starboard boat bay (crane + boat cut, bay floor added, parts added)")
    np.savez_compressed(out, **z); print("wrote", out, "with", n, "volumes")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "stats":
        for p in parts():
            V, F = p.mesh()
            print(p.name, len(V), "vertices", len(F), "faces", "bbox", np.round(V.min(0), 2), np.round(V.max(0), 2))
    elif a and a[0] == "draw":
        print("|".join(f"{p[0]:.3f},{p[1]:.3f},{p[2]:.3f};{q[0]:.3f},{q[1]:.3f},{q[2]:.3f}" for p, q in edges()))
    elif a and a[0] == "carve":
        carve(a[1], a[2])
    else:
        print(__doc__)
