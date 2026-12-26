"""Per-photo table for a step4 work folder: resolution, clicks, tie points, position, view angle.
    python tools_photo_table.py <work dir> [out.csv]
Columns: image,folder,w,h,clicks,click_points,ties,dist_m,cam_x,cam_y,cam_z,height_m,look_down_deg,az_deg
look_down_deg: angle of the optical axis below horizontal (90 = straight down)."""
import collections, csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from step4_anchored_ba import read_model, ascii_name
from ba_numpy import quat_to_R
from work_rs_points import load_tool

work = Path(sys.argv[1]); out = Path(sys.argv[2]) if len(sys.argv) > 2 else work / "photo-table.csv"
cams, images, pts2d, _ = read_model(work / "sparse-v1-text")
tool = load_tool(); photos, _ = tool.catalog()
folder = {}
for p in photos:
    pp = Path(str(getattr(p, "path", p)))
    folder[ascii_name(pp.name).casefold()] = pp.parent.name
clicks = collections.defaultdict(list)
for l in open(work.parent / "points_tool/clicks_manual.csv", encoding="utf-8"):
    q = [v.strip() for v in l.split(",")]
    if len(q) >= 4: clicks[ascii_name(Path(q[0]).name).casefold()].append(q[1])
rows = []
for iid, (q, t, cid, name) in images.items():
    R = quat_to_R(q); C = -R.T @ t; d = R[2]                      # optical axis in world
    m, w, h, _ = cams[cid]; key = name.casefold()
    ties = int((pts2d[iid][:, 2] >= 0).sum()) if len(pts2d[iid]) else 0
    rows.append([name, folder.get(key, "?"), w, h, len(clicks[key]), len(set(clicks[key])), ties,
                 round(float(np.linalg.norm(C - [50, 0, 10])), 1), *np.round(C, 2), round(float(C[2]), 1),
                 round(float(np.degrees(np.arcsin(-d[2]))), 1), round(float(np.degrees(np.arctan2(d[1], d[0]))), 1)])
with open(out, "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f); wr.writerow("image folder w h clicks click_points ties dist_m cam_x cam_y cam_z height_m look_down_deg az_deg".split()); wr.writerows(rows)
print(len(rows), "photos ->", out)
