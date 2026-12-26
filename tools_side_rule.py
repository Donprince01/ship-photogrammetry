"""Which side of Turva a frame shows, from the livery (rules from the user; no footage is mirrored).

    python tools_side_rule.py <image.jpg> [...]

- The diagonal blue stripe rises to the left on the port side and to the right on
  the starboard side: blue edges inside the ship mask are traced as line segments
  (Hough); segments 25-80 deg from horizontal vote by length for their slope.
- A large dark-grey area inside the mask is the helideck: a view from the bow.
Returns 'port', 'stbd', 'bow' or None (undecided), with the votes.
"""
import sys

import cv2
import numpy as np

def imread_u(path, flag=cv2.IMREAD_COLOR):
    """cv2.imread that also opens paths with non-ASCII characters (Windows)."""
    try:
        return cv2.imdecode(np.fromfile(str(path), np.uint8), flag)
    except (OSError, ValueError):
        return None



def side_of(img):
    I = imread_u(img)
    M = imread_u(str(img) + ".mask.png", 0)
    h, w = I.shape[:2]
    s = 960 / w
    I = cv2.resize(I, None, fx=s, fy=s)
    M = cv2.resize(M, (I.shape[1], I.shape[0])) > 127 if M is not None else np.ones(I.shape[:2], bool)
    hsv = cv2.cvtColor(I, cv2.COLOR_BGR2HSV)
    # the stripe is much bluer and darker than the (sometimes bluish) white hull around it
    Ii = I.astype(int)
    bness = Ii[..., 0] - np.maximum(Ii[..., 1], Ii[..., 2])
    thr = max(np.percentile(bness[M], 90), np.percentile(bness[M], 50) + 15) if M.any() else 255
    blue = ((bness > thr) & M).astype(np.uint8)
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    edges = cv2.Canny(blue * 255, 50, 150)
    L = cv2.HoughLinesP(edges, 1, np.pi / 180, 25, minLineLength=max(15, int(M.any(0).sum() * 0.04)), maxLineGap=4)
    vote = 0.0
    for x1, y1, x2, y2 in (L.reshape(-1, 4).astype(float) if L is not None else []):
        ang = np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))
        if 25 < ang < 80:
            n = np.hypot(x2 - x1, y2 - y1)
            vote += n * np.sign((y2 - y1) * (x2 - x1))   # image y down: + means rising to the left
    grey = ((hsv[..., 1] < 35) & (hsv[..., 2] > 50) & (hsv[..., 2] < 140) & M).sum() / max(M.sum(), 1)
    size = np.sqrt(M.sum()) + 1
    v = vote / size
    if grey > 0.35 and abs(v) < 1.0:
        side = "bow"
    elif v > 0.5:
        side = "port"
    elif v < -0.5:
        side = "stbd"
    else:
        side = None
    return side, round(float(v), 2), round(float(grey), 2)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p.split("/")[-1], *side_of(p))
