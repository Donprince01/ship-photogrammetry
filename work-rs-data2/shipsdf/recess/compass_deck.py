"""Compass-deck structure of VL Turva as hard-edged solids (2026-12-20 ... "It looks like the middle bit is empty on the real
vessel, so two structures but the roof level of it is shared").

Measured in the photos (scratchpad tri_tool.py; BA12 frame, metres):
  aft block = the deckhouse with the Border Guard emblem on both sides. Port emblem triangulated from
     ep_ulkovartiolaiva-turva-ampumaharjoitus..., web_reuters, web_yle13 (residuals 1-4 px): x 52.43-54.29, z 23.40-25.31,
     y 3.33-3.46; starboard emblem (commons_Ulkovartiolaiva_Turva on |y| 3.4): x 52.20-54.16, z 23.36-25.27.
     Side walls |y| 3.4, roof z 25.66 (top corners: ep 25.68, commons 25.60-25.68), aft face x 49.9 (ep 50.09,
     web_reuters 49.68), forward face x 56.2 (commons 56.23; pohjantahden_full_s052 / s563 show the edge there).
  v4 (2026-12-20 20:00): the front is RAKED, from the roof edge at x 56.2 down to the deck
     at x 58.0, on both sides (side-face edges fit commons_Turva_Lippujuhlan..., commons_Ulkovartiolaiva_Turva,
     ep_...ampumaharjoituksessa, pohjantahden_full_s052, web_yle13, ep_...ampumaharjoitus-huhtikuussa).
  door recess |y| <= 0.5 up to z 24.95 in the raked face (vertical door at x 56.45): from ahead (NTJIIOt9wHo_s002_0004,
     pohjantahden_full_s069, VMKR3S6uJhY) a dark slot 0.95 m wide, centred, ~0.6 m under the roof edge; from above
     (pohjantahden_full_s052) a dark strip parallel to the raked edges. The v1-v3 "stairway" was this recess on the raked face.
  in front of the house there is NO solid platform (2026-12-20; drone frames 79-Dl9gWnEE_s001_0000 / s005_0006 look down on it): an open box-iron
     triangle at roof level from the house's top front corners to a point at x ~59.7 with the radar pedestal, the network's
     blob there (z 25.7-27.8, triangular in plan) is cut away and the frame is added as thin parts (compass_frame.py via
     stowed_objects.py --compass-frame).
  forward platform at the same roof level (searchlights, radome) on posts, open underneath: from the starboard side
     (commons_Ulkovartiolaiva_Turva) the port-side Sea Tel dome is seen through it.
  between and under them: air ("the middle bit is empty").
The network keeps everything above the roof (mast, exhaust pipes, radome, searchlights: the user wants the mast later).

Writes into a carve npz (tools_shipsdf_carve.py): one cut volume (the space around the structure up to the roof is cleared)
and one add volume (kind 1: the solids, field = min(field, solid)); cuts are applied before adds.
usage: PYTHONPATH=. python work-rs-data2/shipsdf/recess/compass_deck.py <in.npz|-> <out.npz> [--step 0.04]
       ... compass_deck.py stats"""
import sys
import numpy as np

DECK = 22.88                     # compass deck top (control points 38-41: 22.84-22.91)
ROOF = 25.66
G = dict(
    aft=dict(x=(49.9, 58.0), hw=3.4, z=(DECK - 0.10, ROOF)),
    rake=dict(top_x=56.2, foot_x=58.0),           # front face: plane through (56.2, ROOF) and (58.0, DECK)
    door=dict(hw=0.5, top=24.95, x=56.45),          # door recess in the raked face (vertical door plane at x)
    # cleared before the solids are added. v1 cleared x 49.5-61.9, |y| 3.8: that left 0.3-0.4 m slots between the block and
    # the network's leftover bulges (sections 20:00). v2: starts at the aft face (the mast and its legs aft of it stay,
    # flush), clears the bulges out to |y| 4.6 and the overhang above the roof outside the block's sides
    region=[dict(x=(49.9, 61.9), y=(-4.6, 4.6), z=(DECK + 0.08, ROOF)),
            dict(x=(49.9, 56.2), y=(3.4, 4.8), z=(ROOF - 0.02, 27.5)),
            dict(x=(49.9, 56.2), y=(-4.8, -3.4), z=(ROOF - 0.02, 27.5)),
            # v3: the network's blob above the roof also overhung the platform's sides (flat-bottomed after v2's cut)
            dict(x=(56.2, 61.9), y=(2.8, 5.6), z=(ROOF - 0.02, 27.5)),
            dict(x=(56.2, 61.9), y=(-5.6, -2.8), z=(ROOF - 0.02, 27.5)),
            # v4: the network's blob in front of the house above the roof (the box-iron frame, radar and railings merged
            # into a 0.5-2 m thick triangle) -> cleared; the frame comes back as parts (compass_frame.py)
            dict(x=(56.3, 61.9), y=(-3.6, 3.6), z=(ROOF - 0.02, 28.0))],
)


def box_sdf(P, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    q = np.abs(P - (lo + hi) / 2) - (hi - lo) / 2
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def stair_sdf(P, s):
    a, b = np.array(s["top"], float), np.array(s["foot"], float)
    u = (b - a) / np.linalg.norm(b - a); v = np.array([0.0, 1.0, 0.0]); w = np.cross(u, v)
    c = (a + b) / 2 - w * s["ht"] * np.sign(w[2])          # the treads' top surface runs through top and foot
    L = np.stack([(P - c) @ u, (P - c) @ v, (P - c) @ w], -1)
    h = np.array([np.linalg.norm(b - a) / 2, s["hw"], s["ht"]])
    q = np.abs(L) - h
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def post_sdf(P, x, y, r, z0, z1):
    d_r = np.hypot(P[..., 0] - x, P[..., 1] - y) - r
    d_z = np.maximum(z0 - P[..., 2], P[..., 2] - z1)
    q = np.stack([d_r, d_z], -1)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def rake_sdf(P, r):
    n = np.array([ROOF - DECK, 0.0, r["foot_x"] - r["top_x"]]); n /= np.linalg.norm(n)   # outward: forward and up
    return (P - np.array([r["foot_x"], 0.0, DECK])) @ n


def solid(P):
    a, dr = G["aft"], G["door"]
    d = np.maximum(box_sdf(P, (a["x"][0], -a["hw"], a["z"][0]), (a["x"][1], a["hw"], a["z"][1])), rake_sdf(P, G["rake"]))
    d = np.maximum(d, -box_sdf(P, (dr["x"], -dr["hw"], DECK - 0.5), (a["x"][1] + 1.0, dr["hw"], dr["top"])))
    return d


def region(P):
    return np.min([box_sdf(P, (r["x"][0], r["y"][0], r["z"][0]), (r["x"][1], r["y"][1], r["z"][1])) for r in G["region"]], 0)


def grid(lo, hi, step):
    xs, ys, zs = [np.arange(lo[k], hi[k] + 1e-9, step) for k in range(3)]
    return np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), -1)


def write(src, out, step=0.04):
    z = dict(np.load(src)) if src != "-" else {"n": np.array(0)}
    n = int(z["n"])
    lo = np.min([[r["x"][0], r["y"][0], r["z"][0]] for r in G["region"]], 0) - 0.2
    hi = np.max([[r["x"][1], r["y"][1], r["z"][1]] for r in G["region"]], 0) + 0.2
    P = grid(lo, hi, step)
    z[f"grid_{n}"] = region(P).astype(np.float16); z[f"org_{n}"] = lo.astype(np.float32); z[f"step_{n}"] = np.float32(step)
    z[f"kind_{n}"] = np.int32(0)
    print(f"compass deck: cut region {lo.round(2)} - {hi.round(2)}, grid {P.shape[:3]}")
    n += 1
    lo = np.array([49.6, -3.7, DECK - 0.3]); hi = np.array([61.8, 3.7, ROOF + 0.2])
    P = grid(lo, hi, step)
    d = solid(P)
    z[f"grid_{n}"] = d.astype(np.float16); z[f"org_{n}"] = lo.astype(np.float32); z[f"step_{n}"] = np.float32(step)
    z[f"kind_{n}"] = np.int32(1)
    print(f"compass deck: solids {lo.round(2)} - {hi.round(2)}, grid {P.shape[:3]}, {(d < 0).sum() * step ** 3:.1f} m3")
    n += 1
    z["n"] = np.array(n)
    z["info"] = np.array(str(z.get("info", "")) + "; compass deck structure (cut + add)")
    np.savez_compressed(out, **z)
    print("wrote", out, "with", n, "volumes")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "stats":
        for k, v in G.items():
            print(k, v)
    else:
        st = float(a[a.index("--step") + 1]) if "--step" in a else 0.04
        write(a[0], a[1], st)
