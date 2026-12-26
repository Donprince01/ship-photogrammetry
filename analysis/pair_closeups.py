import cv2, numpy as np, sys
SP = "C:/Projects/Turva-Photogrammetry/scratch/"
A = cv2.imread(SP + "close14_run13_sdf_final.jpg"); B = cv2.imread(SP + "close14_run14_sdf_final.jpg")
th, tw = A.shape[0] // 4, A.shape[1] // 2
views = [(1, "Compass deck and bridge top (from ahead)"), (2, "Deck behind the helideck and superstructure front"),
         (3, "Rear superstructure decks (from aft)"), (4, "Aft working deck")]
s = 0.7; W, H = int(tw * s), int(th * s)
rows = []
for k, title in views:
    r, c = divmod(k, 2)
    a = cv2.resize(A[r * th:(r + 1) * th, c * tw:(c + 1) * tw], (W, H), interpolation=cv2.INTER_AREA)
    b = cv2.resize(B[r * th:(r + 1) * th, c * tw:(c + 1) * tw], (W, H), interpolation=cv2.INTER_AREA)
    for img, lab in ((a, "run 13"), (b, "run 14")):
        cv2.rectangle(img, (0, 0), (W, 30), (255, 255, 255), -1)
        cv2.putText(img, f"{lab}: {title}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 160), 2)
    rows.append(np.concatenate([a, np.full((H, 6, 3), 255, np.uint8), b], 1))
    rows.append(np.full((6, rows[-1].shape[1], 3), 255, np.uint8))
out = np.concatenate(rows[:-1], 0)
cv2.imwrite(sys.argv[1], out, [cv2.IMWRITE_JPEG_QUALITY, 88]); print(out.shape)
