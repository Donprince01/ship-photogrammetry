"""Deck photos for ShipSDF (--deck-photos / --deck-zones), from the user's deck remarks in the points tool.

The user marks photos that show deck surfaces with "Bow deck", "Rear deck" or "Top deck" (compass deck on the wheelhouse).
This keeps the marked photos whose BA12 camera can be trusted and writes
  <out>.tsv   name<TAB>zones (comma list of bow / rear / top)<TAB>note
  zones json  {"bow": [x0, x1, ymax, z0, z1], ...} in BA12 metres (x to the bow, y port, z up)
Photos left out (no BA12 camera, mask not trusted, high click error, camera remarks) are listed with the reason.

usage: PYTHONPATH=. python work-rs-data2/shipsdf/deck_photos_prep.py [--max-err 6] [--max-rate 0.1]
"""
import argparse, csv, json, sys
from pathlib import Path

ROOT = Path("work-rs-data2")
SETTINGS = ROOT / "points_tool/points_tool_settings.json"
BA = ROOT / "control-mesh-ba12"
REMARK_ZONE = {"Bow deck": "bow", "Rear deck": "rear", "Top deck": "top"}
# deck boxes in BA12 metres, from the control points (helideck 2/23/44-52 at z 16.7-17.0, forecastle edge 0/5 at x 68.1;
# aft deck floor 33/34/62-67/75/76 at z 7.3-7.9, stern 7 at x 4.8; compass deck 38-41 at z 22.84-22.91, 79/80 at x 46.5).
# Generous in x / y; the z band keeps walls, masts and the deck below out (the normal test in ShipSDF does the rest).
ZONES = {"bow": [68.0, 100.0, 9.0, 15.3, 18.2],
         "rear": [3.0, 30.0, 9.8, 6.6, 9.3],
         "top": [46.0, 66.0, 7.5, 21.9, 24.0]}
CAMERA_REMARKS = ("camera wrong", "check camera (high click error)", "no BA camera", "no BA camera (guessed mesh)",
                  "no mesh overlay")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "shipsdf/deck_photos_20261219.tsv"))
    ap.add_argument("--zones-out", default=str(ROOT / "shipsdf/deck_zones_ba12.json"))
    ap.add_argument("--trust", default=str(ROOT / "shipsdf/photo_trust_ba12_v4.txt"))
    ap.add_argument("--max-err", type=float, default=6.0, help="BA12 click error after adjustment (px) above which a photo is left out")
    ap.add_argument("--max-rate", type=float, default=0.1, help="trust file false-outside rate above which a photo is left out")
    o = ap.parse_args()

    rem = json.load(open(SETTINGS, encoding="utf-8")).get("image_remarks", {})
    marked = {k: sorted({REMARK_ZONE[r] for r in v if r in REMARK_ZONE}) for k, v in rem.items()}
    marked = {k: z for k, z in marked.items() if z}
    cams = set()
    lines = [l for l in open(BA / "realityscan/input/images.txt", encoding="utf-8").read().splitlines() if not l.startswith("#")]
    for line in lines[0::2]:
        p = line.split(maxsplit=9)
        if len(p) == 10:
            cams.add(p[9].strip())
    byfold = {n.casefold(): n for n in cams}
    ba = {r["image"].casefold(): r for r in csv.DictReader(open(BA / "ba-cameras.csv", encoding="utf-8"))}
    rate = {}
    for l in open(o.trust, encoding="utf-8"):
        f = l.rstrip("\n").split("\t")
        if len(f) >= 2:
            rate[f[0].casefold()] = float(f[1])

    keep, skip = [], []
    for k, zones in sorted(marked.items()):
        name = byfold.get(k)
        r = ba.get(k)
        why = None
        bad_rem = [x for x in rem.get(k, []) if x in CAMERA_REMARKS]
        if name is None:
            why = "no BA12 camera"
        elif bad_rem:
            why = "remark: " + "; ".join(bad_rem)
        elif r is None or r["status"] != "ok":
            why = f"BA12 status {r['status'] if r else '?'}"
        elif float(r["err_after"]) > o.max_err:
            why = f"click error {float(r['err_after']):.1f} px"
        elif rate.get(k, 0.0) > o.max_rate:
            why = f"mask trust {rate[k]:.2f}"
        if why:
            skip.append((k, zones, why))
        else:
            keep.append((name, zones, f"err {float(r['err_after']):.1f} px, ties {r['ties']}, rate {rate.get(k, 0.0):.3f}"))

    with open(o.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# deck photos from the user's points-tool deck remarks (deck_photos_prep.py); name<TAB>zones<TAB>note\n")
        for n, z, note in keep:
            fh.write(f"{n}\t{','.join(z)}\t{note}\n")
    json.dump(dict(ZONES, _note="BA12 metres: x0, x1, |y| max, z0, z1"), open(o.zones_out, "w", encoding="utf-8"), indent=1)
    cnt = lambda rows, z: sum(z in r[1] for r in rows)
    print(f"marked {len(marked)} photos: kept {len(keep)} (bow {cnt(keep, 'bow')}, rear {cnt(keep, 'rear')}, top {cnt(keep, 'top')}), "
          f"left out {len(skip)}")
    why = {}
    for k, z, w in skip:
        why.setdefault(w.split(" ")[0] + " " + w.split(" ")[1] if w.startswith(("click", "mask")) else w, []).append(k)
    for w, ks in sorted(why.items(), key=lambda t: -len(t[1])):
        print(f"  {len(ks):3d}  {w}: {', '.join(ks[:12])}{' ...' if len(ks) > 12 else ''}")
    for k, z, w in skip:
        if w.startswith(("click", "mask")):
            print(f"       {k}: {w}")
    print(f"wrote {o.out} and {o.zones_out}")


if __name__ == "__main__":
    sys.exit(main())
