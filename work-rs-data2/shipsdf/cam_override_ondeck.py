"""On-deck photos the BA solved with a telephoto lens (2026-12-20).
Re-solves each pose from the user's clicks at a fixed normal focal length and writes cam_overrides_ondeck_20261220.json
(name -> R, t world->camera in the BA12 frame, fx, fy, cx, cy). The texture tool takes it with --cam-override.
  commons ..._helicopter_demonstration.jpg: EXIF Canon R5 + RF24-70 at 40 mm, full 2:3 frame -> 40 mm-eq.
      Camera lands at the aft edge of the z~19 deck just aft of the compass deck, starboard side, ~1.3 m above it.
  user_aftdeck_heli.jpg: a crop (1179x1373), lens unknown; 50 mm-eq relative to the crop puts the camera 1.8 m above the same
      deck (port of the centreline), sees all its clicked points, and fits point 89 (stairs) at the bottom of the photo.
  Points 33/34 are left out of both solves: they miss by 80-250 px at every focal length (also 25-66 px median in other photos).
tex_exclude: photo regions (full-res px) the texture leaves out: foreground the mesh lacks (railings and tarps at the
  forward end of the aft deck, the white deckhouse / blue cradle / stairs beside the camera, the mast stays) and the
  fast-rope with the soldiers; painted onto the deck behind them they showed as railings drawn flat on the deck.
usage: PYTHONPATH=. python work-rs-data2/shipsdf/cam_override_ondeck.py"""
import csv, json, ntpath, numpy as np, cv2
from tools_sil_eval import read_cameras
BA = "work-rs-data2/control-mesh-ba12"
OUT = "work-rs-data2/shipsdf/cam_overrides_ondeck_20261220.json"
SOLVE = {"commons_Finnish_Border_Guard_taking_over_ship_with_helicopter_demonstration.jpg": (40.0, {"point 33", "point 34"}),
         "user_aftdeck_heli.jpg": (50.0, {"point 33", "point 34"})}
EXCLUDE = {
    "commons_Finnish_Border_Guard_taking_over_ship_with_helicopter_demonstration.jpg": [
        [[0, 2720], [2334, 2720], [2334, 3500], [0, 3500]],                    # railings, grating, tarp, roof below the camera
        [[0, 2400], [560, 2440], [720, 2720], [0, 2720]],                      # white deckhouse at the left edge
        [[990, 1950], [1230, 1950], [1230, 2580], [990, 2580]]],               # fast-rope, soldier, bag
    "user_aftdeck_heli.jpg": [
        [[0, 1235], [1179, 1235], [1179, 1373], [0, 1373]],                    # railings and tarps, deck edge below the camera
        [[0, 800], [250, 800], [320, 1030], [320, 1235], [0, 1235]],           # davit, blue cradle, railing (starboard)
        [[940, 980], [1179, 960], [1179, 1235], [940, 1235]],                  # stairs, buoy, crane (port)
        [[793, 700], [830, 700], [830, 1373], [793, 1373]],                    # mast stay hanging in front of the deck
        [[995, 700], [1015, 700], [1072, 1373], [1050, 1373]],                 # second stay
        [[465, 700], [605, 700], [605, 1040], [465, 1040]]]}                   # fast-rope, soldiers, bag
pts = {r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open(f"{BA}/ba-points.csv", encoding="utf-8")) if r["x"] not in ("", "nan")}
pts.update({r["point"]: [float(r[k]) for k in "xyz"] for r in csv.DictReader(open("work-rs-data2/shipsdf/cp_overrides_20261219b.csv", encoding="utf-8"))})
cams = {c["name"]: c for c in read_cameras(BA)}
out = {}
for n, (feq, excl) in SOLVE.items():
    c = cams[n]; W, H = c["w"], c["h"]
    cl = {r[1]: (float(r[2]), float(r[3])) for r in csv.reader(open("work-rs-data2/points_tool/clicks_manual.csv", encoding="utf-8"))
          if len(r) >= 4 and ntpath.basename(r[0]) == n and r[1] in pts}
    ks = sorted((k for k in cl if k not in excl), key=lambda k: int(k.split()[1]))
    X = np.array([pts[k] for k in ks]); u = np.array([cl[k] for k in ks])
    fx = feq / 36 * max(W, H); K = np.array([[fx, 0, c["cx"]], [0, fx, c["cy"]], [0, 0, 1.0]])
    ok, rv, tv = cv2.solvePnP(X, u, K, None, flags=cv2.SOLVEPNP_SQPNP)
    ok, rv, tv = cv2.solvePnP(X, u, K, None, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
    R = cv2.Rodrigues(rv)[0]; t = tv[:, 0]; C = -R.T @ t
    e = np.linalg.norm(cv2.projectPoints(X, rv, tv, K, None)[0][:, 0] - u, axis=1)
    C0 = -c["R"].T @ c["t"]
    print(f"{n[:60]}: {feq:.0f} mm-eq (BA {c['fx'] * 36 / max(W, H):.0f}), camera {np.round(C, 2)} (BA {np.round(C0, 1)}), "
          f"{len(ks)} clicks rms {np.sqrt((e ** 2).mean()):.1f} px max {e.max():.0f} ({ks[int(e.argmax())]})")
    out[n] = dict(R=R.tolist(), t=t.tolist(), fx=fx, fy=fx, cx=c["cx"], cy=c["cy"], focal_mm_eq=feq, camera=np.round(C, 3).tolist(),
                  ba_focal_mm_eq=round(c["fx"] * 36 / max(W, H), 1), ba_camera=np.round(C0, 2).tolist(),
                  clicks_used=[k.split()[1] for k in ks], clicks_left_out=sorted(k.split()[1] for k in excl if k in cl),
                  rms_px=round(float(np.sqrt((e ** 2).mean())), 2), tex_exclude=EXCLUDE.get(n, []))
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
print("wrote", OUT)
