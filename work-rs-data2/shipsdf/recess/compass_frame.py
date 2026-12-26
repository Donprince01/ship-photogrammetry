"""Open box-iron frame in front of the compass-deck house, as thin closed parts (2026-12-20 ... "its almost
triangle shaped, with box iron and a small square footpath in the middle").

What the photos show (BA12 frame, metres; drone frames 79-Dl9gWnEE_s001_0000 and _s005_0006 look down on it):
  - two box-iron beams from the house's top front corners (x 56.2, |y| ~3.2) converge forward to a short front beam at
    x ~59.7 (the network's own blob above the roof is a triangle with its point at x 59.7-60.2, sections z 25.75-26.0);
  - a small square grating walkway in the middle, around (58.4, 0), on two bearers;
  - the radar on a post at the walkway's starboard edge (antenna triangulated at x 57.76, y -0.68, z 27.34); the two
    searchlights sit near the point (not modelled).
The top of the frame is at the house's roof level (z 25.66): "two structures but the roof level of it is shared".
The space under it is open down to the compass deck.

usage: PYTHONPATH=. python work-rs-data2/shipsdf/recess/compass_frame.py draw <out.jpg> <photo,photo,...> [--h 420] [--cols 3]
       PYTHONPATH=. python work-rs-data2/shipsdf/recess/compass_frame.py stats"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from stowed_objects import Part

ROOF = 25.66
G = dict(
    base_x=56.25, base_hw=3.2,                 # rear ends of the two side beams (house's top front corners)
    apex_x=59.7, apex_hw=0.45,                 # front beam (the cut-off point of the triangle)
    beam_w=0.20, beam_h=0.25,                  # box iron section
    bearers_x=(57.4, 58.7),                    # walkway bearers, side beam to side beam
    walk=dict(x=(57.4, 58.7), hw=0.65, t=0.05),            # small square footpath (grating), 1.3 x 1.3 m
    # radar: antenna centre triangulated at (57.76, -0.68, 27.34) from commons_Turva_Lippujuhlan... + ep_...huhtikuussa
    # (residuals 1.6 / 2.1 px); post ~0.28 m, turning unit ~0.6 m, bar ~0.2 m thick
    ped=dict(x=57.78, y=-0.65, hw=0.14, top=26.6),         # radar post on the walkway's starboard edge
    unit=dict(hw=0.30, top=27.15),                         # turning unit
    ant=dict(len=2.6, w=0.30, z=(27.15, 27.35)),           # antenna bar (it turns; drawn athwartships)
)


def beam(part, a, b, w, h):
    """closed box beam from a to b; w = width across (horizontal), h = height (vertical) for non-vertical beams"""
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


def half_width(x):
    g = G
    return g["base_hw"] + (x - g["base_x"]) / (g["apex_x"] - g["base_x"]) * (g["apex_hw"] - g["base_hw"])


def members():
    """(name, a, b, w, h) of every box"""
    g = G; zc = ROOF - g["beam_h"] / 2; w, h = g["beam_w"], g["beam_h"]
    out = []
    for s, nm in ((1, "port"), (-1, "stbd")):
        out.append((f"{nm}_side_beam", (g["base_x"], s * g["base_hw"], zc), (g["apex_x"], s * g["apex_hw"], zc), w, h))
    out.append(("front_beam", (g["apex_x"], -g["apex_hw"] - w / 2, zc), (g["apex_x"], g["apex_hw"] + w / 2, zc), w, h))
    for x in g["bearers_x"]:
        hw = half_width(x)
        out.append((f"bearer{x:g}", (x, -hw, zc), (x, hw, zc), 0.12, 0.18))
    k = g["walk"]
    out.append(("walkway", (k["x"][0], 0.0, ROOF + 0.01 - k["t"] / 2), (k["x"][1], 0.0, ROOF + 0.01 - k["t"] / 2), 2 * k["hw"], k["t"]))
    p, u, a = g["ped"], g["unit"], g["ant"]
    out.append(("radar_pedestal", (p["x"], p["y"], ROOF), (p["x"], p["y"], p["top"]), 2 * p["hw"], 2 * p["hw"]))
    out.append(("radar_unit", (p["x"], p["y"], p["top"]), (p["x"], p["y"], u["top"]), 2 * u["hw"], 2 * u["hw"]))
    za = sum(a["z"]) / 2
    out.append(("radar_antenna", (p["x"], p["y"] - a["len"] / 2, za), (p["x"], p["y"] + a["len"] / 2, za), a["w"], a["z"][1] - a["z"][0]))
    return out


def parts():
    frame = Part("compass_deck_frame", (168, 172, 176))
    radar = Part("compass_deck_radar", (236, 236, 232))
    for nm, a, b, w, h in members():
        beam(radar if nm.startswith("radar") else frame, a, b, w, h)
    return [frame, radar]


def edges():
    """outline segments of every box, for photo overlays"""
    segs = []
    for nm, a, b, w, h in members():
        p = Part("x", (0, 0, 0)); beam(p, a, b, w, h)
        c = np.zeros((2, 2, 2, 3))
        a_, b_ = np.asarray(a, float), np.asarray(b, float); t = (b_ - a_) / np.linalg.norm(b_ - a_)
        if abs(t[2]) < 0.9:
            n = np.cross(t, [0.0, 0.0, 1.0]); n /= np.linalg.norm(n); u = np.cross(n, t)
        else:
            n = np.array([1.0, 0.0, 0.0]); u = np.cross(n, t); u /= np.linalg.norm(u)
        for i, P in enumerate((a_, b_)):
            for j, sj in enumerate((-0.5, 0.5)):
                for k, sk in enumerate((-0.5, 0.5)):
                    c[i, j, k] = P + sj * h * u + sk * w * n
        for j in range(2):
            for k in range(2):
                segs.append((c[0, j, k], c[1, j, k]))
        for i in range(2):
            segs += [(c[i, 0, 0], c[i, 0, 1]), (c[i, 0, 1], c[i, 1, 1]), (c[i, 1, 1], c[i, 1, 0]), (c[i, 1, 0], c[i, 0, 0])]
    return segs


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "stats":
        for nm, p, q, w, h in members():
            print(nm, np.round(p, 2), np.round(q, 2), w, h)
    elif a and a[0] == "draw":
        polys = "|".join(f"{p[0]:.3f},{p[1]:.3f},{p[2]:.3f};{q[0]:.3f},{q[1]:.3f},{q[2]:.3f}" for p, q in edges())
        print(polys)
