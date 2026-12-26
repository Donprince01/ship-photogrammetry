"""Point 57's clicks sit on two spots 3.6 m apart. Keep the blue-band corner (spot A) as 57; move the clicks on the second
spot (B: aft end of the white wall's top edge, 3.6 m further aft) to the new point 87. Lines are rewritten byte for byte
except ',point 57,' -> ',point 87,' on the B clicks. Run only while the points tool is closed."""
import csv, ntpath
from pathlib import Path
import numpy as np

HERE = Path("C:/Projects/Turva-Photogrammetry/work-rs-data2/points_tool")
S = "C:/Projects/Turva-Photogrammetry/scratch"
asg = np.load(f"{S}/split57_assign.npy", allow_pickle=True)
# photos without a usable BA camera, decided from the guessed cameras and by looking at the crops
manual = {"11754869_1613393272250374_5098268463050516841_o.jpg": "B", "exj6grexrks_s007_0000.jpg": "B",
          "exj6grexrks_s007_0025.jpg": "B", "exj6grexrks_s008_0010.jpg": "B",
          "2wvuv9ymxco_s004_0014.jpg": "A", "2wvuv9ymxco_s004_0015.jpg": "A", "commons_turva__helsinki__2019__03_.jpg": "A",
          "imgp4931_b.jpg": "A", "imgp5204_b.jpg": "A", "g4baeardmna_s002_0012.jpg": "A", "g4baeardmna_s002_0015.jpg": "A",
          "jsci0017_b.jpg": "?"}
to87 = set()
for path, u, v, lab in asg:
    key = ntpath.basename(path).casefold()
    lab = manual.get(key, lab) if lab in ("no camera", "unclear") else lab
    if lab == "B":
        to87.add((path, round(float(u), 2), round(float(v), 2)))
f = HERE / "clicks_manual.csv"
raw = f.read_bytes()
lines = raw.splitlines(keepends=True)
out, n = [], 0
for line in lines:
    text = line.decode("utf-8")
    row = next(csv.reader([text.rstrip("\r\n")]), [])
    if len(row) >= 4 and row[1].strip() == "point 57" and (row[0], round(float(row[2]), 2), round(float(row[3]), 2)) in to87:
        text = text.replace(",point 57,", ",point 87,", 1); n += 1
    out.append(text.encode("utf-8"))
assert n == len(to87), (n, len(to87))
f.write_bytes(b"".join(out))
print(f"moved {n} clicks from point 57 to point 87")
