"""On-deck photos: solved focal length (35 mm equivalent), camera position, EXIF focal if any."""
import os, glob, re, numpy as np
from PIL import Image
from tools_sil_eval import read_cameras
cams = {c["name"]: c for c in read_cameras("work-rs-data2/control-mesh-ba12")}
def exif_f(path):
    try:
        ex = Image.open(path).getexif(); sub = ex.get_ifd(0x8769)
        f35 = sub.get(0xA405); f = sub.get(0x920A); mk = ex.get(0x0110)
        return (float(f35) if f35 else None, float(f) if f else None, mk)
    except Exception as e:
        return (None, None, None)
rows = []
for d in sorted(glob.glob("work-rs-data2/by_angle/*_Ondeck_*")):
    for p in sorted(glob.glob(d + "/*")):
        n = os.path.basename(p)
        if not n.lower().endswith((".jpg", ".jpeg", ".png", ".webp")): continue
        c = cams.get(n)
        if c is None:
            # video frames may be stored under a different extension/name
            rows.append((os.path.basename(d), n, None, None, None, exif_f(p))); continue
        f35 = c["fx"] * 36.0 / max(c["w"], c["h"])
        C = -c["R"].T @ c["t"]
        rows.append((os.path.basename(d), n, f35, C, (c["w"], c["h"]), exif_f(p)))
for d, n, f35, C, wh, ex in rows:
    if f35 is None:
        print(f"{d[:27]:27s} {n[:58]:58s}  not in BA"); continue
    exs = f"EXIF 35mm {ex[0]:.0f}" if ex[0] else (f"EXIF f {ex[1]:.1f}mm {ex[2]}" if ex[1] else "no EXIF focal")
    print(f"{d[:27]:27s} {n[:58]:58s} solved {f35:6.1f} mm-eq  C {np.round(C, 1)}  {wh[0]}x{wh[1]}  {exs}")
