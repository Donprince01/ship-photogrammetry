"""Write a derived clicks file for one pipeline run; the points tool's clicks_manual.csv is only read.

    python tools_clicks_derive.py <out.csv> [--drop NAME ...] [--scale NAME=FACTOR ...]

--drop  leaves every click on that photo (file name) out.
--scale multiplies that photo's click pixels (pixel-centre convention), for a photo swapped for a
        bigger copy of the same picture (step4_control_mesh.py --swap).
"""
import argparse, csv
from pathlib import Path
import config

SRC = config.ROOT / "work-rs-data2/points_tool/clicks_manual.csv"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--drop", action="append", default=[])
    ap.add_argument("--scale", action="append", default=[])
    o = ap.parse_args()
    drop = {n.casefold() for n in o.drop}
    scale = {k.strip().casefold(): float(v) for k, v in (s.split("=", 1) for s in o.scale)}
    n_in = n_out = n_scaled = 0
    with SRC.open(newline="", encoding="utf-8-sig") as f, o.out.open("w", newline="", encoding="utf-8") as g:
        w = csv.writer(g)
        for path, label, u, v in csv.reader(f, skipinitialspace=True):
            n_in += 1
            name = path.replace("\\", "/").rsplit("/", 1)[-1].casefold()
            if name in drop:
                continue
            if name in scale:
                s = scale[name]; u, v = f"{(float(u)+.5)*s-.5:.2f}", f"{(float(v)+.5)*s-.5:.2f}"; n_scaled += 1
            w.writerow((path, label, u, v)); n_out += 1
    print(f"{n_in} clicks read, {n_out} written ({n_in-n_out} dropped, {n_scaled} scaled) -> {o.out}")


if __name__ == "__main__":
    main()
