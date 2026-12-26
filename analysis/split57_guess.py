import sys, ntpath, numpy as np
sys.path.insert(0, ".")
import tools_ba_cams as B
A = np.array([41.113, 8.359, 16.943]); Bp = np.array([37.505, 8.37, 16.893])
X, poses = B.load("work-rs-data2/guess-cams-ba12")
asg = np.load(sys.argv[1], allow_pickle=True)
for path, u, v, lab in asg:
    if lab not in ("no camera", "unclear"): continue
    key = ntpath.basename(path).casefold()
    if key in poses:
        qa = B.project(poses[key], A); qb = B.project(poses[key], Bp)
        ea = np.hypot(qa[0] - u, qa[1] - v); eb = np.hypot(qb[0] - u, qb[1] - v)
        print(f"{lab:9s} {key:60s} guessed camera: err A {ea:6.0f} px  B {eb:6.0f} px   A at ({qa[0]:.0f},{qa[1]:.0f}) B at ({qb[0]:.0f},{qb[1]:.0f}) click ({u:.0f},{v:.0f})")
    else:
        print(f"{lab:9s} {key:60s} no guessed camera either")
