"""Add points 81-86 (suggestions A-F of suggested_points_20261218/SUGGESTED_POINTS.md) to the points tool, the way its
own "New point" button does: points_rhino.csv gets 'point N,nan,nan,nan,0.1', points_new_notes.csv the description.
Run only while the points tool is closed."""
import csv
from pathlib import Path

HERE = Path("C:/Projects/Turva-Photogrammetry/work-rs-data2/points_tool")
PORT = "suggested_points_20261218/port_wheelhouse_ep_vartiolaiva-turva.jpg"
STBD = "suggested_points_20261218/stbd_wheelhouse_commons_Turva_Lippujuhlan.jpg"
NEW = [
    (81, f"Wheelhouse side door, PORT: top AFT corner of the door frame (suggestion A; picture {PORT})"),
    (82, f"Wheelhouse side door, STBD: top AFT corner of the door frame (suggestion B, mirror of 81; picture {STBD})"),
    (83, f"Wheelhouse roof edge (compass deck edge), PORT: its AFT outer end, where the roof edge stops (suggestion C; picture {PORT})"),
    (84, f"Wheelhouse roof edge (compass deck edge), STBD: its AFT outer end, where the roof edge stops (suggestion D, mirror of 83; picture {STBD})"),
    (85, f"Wheelhouse side, PORT: first rectangular side window behind the angled window aft of the bridge wing, top FORWARD corner of its frame (suggestion E; picture {PORT})"),
    (86, f"Wheelhouse side, STBD: first rectangular side window behind the angled window aft of the bridge wing, top FORWARD corner of its frame (suggestion F, mirror of 85; picture {STBD})"),
]
pts = HERE / "points_rhino.csv"
have = {row[0].strip() for row in csv.reader(pts.open(newline="", encoding="utf-8-sig")) if row}
assert max(int(l.split()[1]) for l in have if l.startswith("point ")) == 80, "expected points up to 80"
assert not any(f"point {n}" in have for n, _ in NEW), "81-86 already there"
data = pts.read_bytes()
prefix = b"" if not data or data.endswith(b"\n") else b"\r\n"
with pts.open("ab") as f:
    f.write(prefix + b"".join(f"point {n},nan,nan,nan,0.1\r\n".encode() for n, _ in NEW))
notes = HERE / "points_new_notes.csv"
nd = notes.read_bytes()
with notes.open("a", newline="", encoding="utf-8") as f:
    if nd and not nd.endswith(b"\n"):
        f.write("\r\n")
    w = csv.writer(f)
    for n, d in NEW:
        w.writerow([f"point {n}", d, "2026-12-19"])
print("added", ", ".join(f"point {n}" for n, _ in NEW))
