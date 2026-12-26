"""24 = inside of the STBD towrope catcher (faces port), 32 = inside of the PORT one (faces stbd).
Visible from astern, from above, or from the opposite side across the deck; not from its own side or from ahead."""
import csv, ntpath, sys, collections, numpy as np
sys.path.insert(0, "C:/Projects/Turva-Photogrammetry")
import tools_ba_cams as B
X, pose = B.load("work-rs-data2/control-mesh-ba12")
_, poseG = B.load("work-rs-data2/guess-cams-ba12")
rows = list(csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8-sig")))
for lab, own in (("point 24", -1), ("point 32", +1)):
    P = X[lab]; out = []
    for r in rows:
        if len(r) < 4 or r[1].strip() != lab: continue
        k = ntpath.basename(r[0]).casefold(); ps = pose.get(k) or poseG.get(k)
        if ps is None: out.append((k, None, None, None, None)); continue
        C = -ps[0].T @ ps[1]; v = C - P
        az = np.degrees(np.arctan2(v[1], v[0]))                 # from the point: 0 ahead, +90 port, 180 astern
        el = np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))
        e = np.linalg.norm(B.project(ps, P) - np.array([float(r[2]), float(r[3])]))
        out.append((k, az, el, e, "BA12" if k in pose else "guess"))
    def side(az): return "own side" if own * az > 30 and abs(az) < 150 else ("ahead" if abs(az) < 30 else ("astern" if abs(az) > 150 else "other side"))
    cnt = collections.Counter(side(a) if a is not None else "no camera" for _, a, *_ in out)
    print(f"{lab}: {len(out)} clicks  {dict(cnt)}")
    for k, az, el, e, src in sorted(out, key=lambda x: (x[1] is None, x[1] if x[1] is not None else 0)):
        if az is None or (side(az) in ("own side", "ahead") and el < 20):
            print(f"   {k[:52]:52s} " + ("no camera" if az is None else f"az {az:5.0f}  elev {el:4.0f}  err {e:5.0f} px  {src}  [{side(az)}]"))
