"""Rope catcher masks: blue hull out (the catchers are white), bad masks into drop_auto.txt (25 Dec 2026)
the measured checks decide first (points of the part covered, points around it not covered, little outside the envelope); then the scenes in which the gaps between the posts were filled (looked at)"""
import csv, glob, os, re, shutil, sys
from pathlib import Path
import cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "."); import tools_ship_points as SP
cv2.setNumThreads(1); O = Path("work-rs-data2/objects")
# by eye (sheets eval/pass_catch_*.jpg): scene pattern -> rule for the frames that may stay
EYE = dict(catch_port=[(r"2wvUV9YMxco_s001_", None), (r"2wvUV9YMxco_s005_", lambda r: r["px"] >= 20 and r["fill"] <= .30), (r"pohjantahden_full_s052_0002", None), (r"kzPVXWsR3RA_s000_", lambda r: r["fill"] <= .32)],
           catch_stbd=[(r"web_dngroup", None), (r"C-kt0kA8Kuw_s000_", lambda r: r["fill"] <= .25), (r"kzPVXWsR3RA_s000_", lambda r: r["fill"] <= .20), (r"Partiovene", None), (r"2wvUV9YMxco_s005_", lambda r: r["fill"] <= .25), (r"IMGP5207", None), (r"2wvUV9YMxco_s001_", None), (r"ampumaharjoituksessa", None), (r"g4bAEaRdmnA", None)])


def main(o):
    D = O / o / "masks_auto"; keep = O / o / "masks_auto_sam"
    if not keep.is_dir(): shutil.copytree(D, keep)
    f = lambda r, k: float(r[k]) if r[k] not in ("", "nan") else 0.; R = list(csv.DictReader(open(glob.glob(str(D / "score_*.csv"))[0]))); drop, use = [], []
    for r in R:
        p = r["photo"]; q = dict(px=f(r, "px_per_m"), fill=f(r, "fill")); ok = f(r, "kept_back_covered") >= .6 and f(r, "around_covered") <= .06 and f(r, "leak") <= .06
        for pat, rule in EYE[o]:
            if ok and re.search(pat, p): ok = bool(rule and rule(q))
        (use if ok else drop).append(p)

    def fix(p):
        n = next((keep / x for x in (p + ".png", Path(p).stem + ".png") if (keep / x).is_file()), None); M = cv2.imread(str(n), 0); I = cv2.imread(str(SP.BA / "dense/images" / p)); s = M.shape
        H = cv2.cvtColor(cv2.resize(I, (s[1], s[0]), interpolation=cv2.INTER_AREA) if I.shape[:2] != s else I, cv2.COLOR_BGR2HSV); b = (H[..., 0] > 98) & (H[..., 0] < 126) & (H[..., 1] > 120) & (H[..., 2] > 40); b = cv2.dilate(cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((3, 3), np.uint8)) > 0
        k = b & (M >= 200); M[k] = 110; cv2.imwrite(str(D / n.name), M); return p, int(k.sum()), int((M >= 200).sum())
    with ThreadPoolExecutor(4) as ex: X = list(ex.map(fix, use))
    (O / o / "drop_auto.txt").write_text("\n".join(drop) + "\n", encoding="utf-8"); S = {}
    for p in use: m = re.match(r"(.+_s\d+)_\d+\.", p); S[m.group(1) if m else p] = S.get(m.group(1) if m else p, 0) + 1
    print(f"{o}: {len(use)} masks in {len(S)} scenes stay, {len(drop)} dropped; blue taken out of {sum(a[1] > .02 * a[2] for a in X)} of them; scenes {S}")


if __name__ == "__main__": [main(o) for o in sys.argv[1:]]
