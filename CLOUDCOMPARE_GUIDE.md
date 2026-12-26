# CloudCompare: rough alignment by hand, fine alignment by ICP

## What goes in

| Role | File |
|---|---|
| **Reference** (stays put) | `C:\Projects\Turva-Photogrammetry\cc\turva_hull_rhino.obj`: your Rhino model (hull + superstructure), cleaned by `tools_rhino_obj.py` (mm → m, Y-up → Z-up, curves removed). X = 4…99 m, bow at +X, Z = −3…23 m |
| **To align** (moves) | `C:\Projects\Turva-Photogrammetry\work-rs-data2\photos2\export\turva_final_closed.obj` (photogrammetry, bow at +X, Z = up, centred on X = 0) |

Both models already point the same way (bow +X, up +Z). The alignment is mostly a shift of about 52 m along X, plus a small height change. The photogrammetry model has no underwater hull, and its mast area is a noisy blob, so expect a partial overlap.

Don't use the helideck piece (`work-rs-data2\heli-piece`). Its texture looks right, but the geometry is a flat sheet: 99 % of it lies within ±0.3 m of a plane, including the railings and the bridge front, and the touchdown circle comes out 3–5× longer than wide. ICP can't lock a flat sheet in place, and a uniform scale can't make it round. The deck is better drawn in Rhino from the GA and the photos.

## Step 1: open both

1. Drag both files into CloudCompare. If it asks about "Global shift", click **Yes** (it keeps the numbers small).
2. In the DB Tree (left), click a model, then **Edit > Colors > Set unique** and give the two models different colours. That makes the overlap easy to see.

## Step 2: rough alignment (you pick the same points on both)

1. Hold **Ctrl** and select both models in the DB Tree.
2. Click **Tools > Registration > Align (point pairs picking)**.
3. In the dialog, set the **reference** to the Rhino hull and the **aligned** entity to the photogrammetry model (use the swap button if they're the wrong way round).
4. Tick **adjust scale**.
5. Click a point on the aligned model, then the same point on the reference. It becomes A0 ↔ R0. Repeat for at least 4 points, spread far apart and **not on one line**:

   | # | Point | Why |
   |---|---|---|
   | 0 | Stem top (bow tip at deck edge) | front end |
   | 1 | Transom, starboard deck corner | back end, one side |
   | 2 | Transom, port deck corner | back end, other side (sets the roll) |
   | 3 | Deck edge, starboard, in line with the bridge front | middle |
   | 4 | Deck edge, port, same frame | middle, other side |

6. Click **Align**. The RMS appears in the dialog. A few decimetres is fine. Several metres means a pair is wrong: delete it in the list and pick it again.
7. Click the green **✓** to apply.

Hide one model (checkbox) and toggle it back to check by eye.

## Step 3: fine alignment (ICP does it)

1. Select both models again and click **Tools > Registration > Fine registration (ICP)**.
2. Set the reference to the Rhino hull again.
3. Use these settings:
   - **Final overlap**: 50 %. The photogrammetry model has superstructure that isn't in the hull model, and the hull has an underwater part that isn't in the photogrammetry model.
   - **Adjust scale**: ticked.
   - **Number of iterations / RMS difference**: leave at the defaults.
4. Click OK. The console (View > Console) prints the final RMS and the **4×4 transformation matrix**.

## Step 4: save the result

- Select the moved model and click **File > Save**. Save it as OBJ to `C:\Projects\Turva-Photogrammetry\cc\turva_aligned.obj`.
- Or copy the matrix from the console into `cc\matrix.txt`. I can then apply it to the full-resolution textured model myself, since CloudCompare's OBJ export can drop the texture.

## Useful extra: see where they differ

Select both models and click **Tools > Distances > Cloud/Mesh Dist**, with the reference set to the hull. It colours the photogrammetry model by its distance to your hull. Blue/green means it matches; red shows where the photo model or the Rhino hull is off.

## Videos

I didn't find one official video. These YouTube searches turn up short walkthroughs of exactly these two tools:
- `CloudCompare align point pairs picking`
- `CloudCompare ICP fine registration`

Written guides:
- Align: https://cloudcompare.org/doc/wiki/index.php/Align
- ICP: https://www.cloudcompare.org/doc/wiki/index.php?title=ICP
