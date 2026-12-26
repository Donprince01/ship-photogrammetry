# Control points in RealityScan: linking the helideck to the hull

RealityScan aligned Turva into 28 separate components. The aerial photos and
the helideck shots sit in small components of their own, so the helideck
stays a grey skin. Control points (CPs) tie those components together. You
click the **same physical point** in images from different components, and
the next alignment merges them.

You only place the CPs and save the project. Claude does the re-alignment,
mesh, texture, scaling and export headless afterwards.

## 1. Open the project

- Start **RealityScan 2.2**.
- Open the project: `C:\Projects\Turva-Photogrammetry\work-rs-data2\photos2\turva.rsproj`.
- **First save a copy** with *Save as*:
  `C:\Projects\Turva-Photogrammetry\work-rs-data2\photos2-cp\turva.rsproj`.
  Keep the folder level the same, because the image paths are relative (`..\input\...`).
- **Layout:** use a layout with the **1Ds** panel (tree on the left) and **two 2D
  views** next to each other. That way you can drag a point from one image into the other.
  In the 1Ds panel, *Inputs* lists the images and *Components* the 28 parts.

## 2. Images to use

See `CONTROL_POINTS_images.jpg` in the project folder; the letters below refer to it.
Find an image in the 1Ds panel under *Inputs* (type part of the name in the filter).

| Letter | Image | What it shows |
|---|---|---|
| A | `flickr_31926343903.jpg` | **Aerial**, starboard bow quarter, whole ship + helideck |
| B | `flickr_32360542880.jpg` | **Aerial**, starboard side |
| C | `buildproces_aerial_b0a3c2610b8feb2b3345ca6fe4c3bfd24ba6d700.jpg` | **Aerial**, starboard bow quarter (small image) |
| D | `pohjantahden_full_s489_0014.jpg` | From the helicopter: helideck + bow, from above |
| E | `pohjantahden_full_s311_0006.jpg` | Helideck seen from the bridge |
| F | `pohjantahden_full_s323_0022.jpg` | Helideck seen from the bridge, with rails/fittings |
| G | `pohjantahden_full_s069_0000.jpg` | From the helideck looking aft at the bridge and mast |
| I | `C-kt0kA8Kuw_s000_0073.jpg` | Side view, starboard bow (main component) |
| J | `kzPVXWsR3RA_s000_0000.jpg` | Side view, port, whole ship (main component) |

**I** and **J** belong to the main hull model. **A–G** are the views that need attaching.

## 3. Points to click (5–6 are enough)

Place each point in **at least 3 images**, and always include at least one side
view (I or J) plus one aerial or helideck image (A–G).

| # | Name | Where exactly | Visible in |
|---|---|---|---|
| 1 | `bow_tip` | Top of the stem, where the bow meets the deck edge | A, B, C, D, I, J |
| 2 | `mast_top` | Highest point of the main mast (top of the radar/antenna stack) | A, B, C, G, I, J |
| 3 | `bridge_front_stbd` | Lowest starboard corner of the bridge front windows | A, B, C, G, I |
| 4 | `stripe_top` | Upper end of the wide blue diagonal stripe, where it meets the top of the hull side (starboard) | A, B, C, I |
| 5 | `heli_centre` | Centre of the helideck circle | A, C, D, E, F |
| 6 | `heli_front_edge` | Foremost point of the helideck edge (centreline) | A, C, D, E, F |

Points 5 and 6 don't appear in the side views, but they link E/F (from the
bridge) to the aerial images. Through points 1–4, the aerials are linked to I/J.

## 4. Placing a point

1. Open the first image in a 2D view, for example **A**.
2. *Alignment* tab → **Control Points** (add control point), then click the exact spot.
   A point appears in the 1Ds panel under *Control points*. Rename it (e.g. `bow_tip`).
3. Open the next image (e.g. **I**) in the other 2D view, and **drag the point's
   name from the 1Ds panel onto the same spot** in that image.
4. Repeat for each image in the list. Zoom in (mouse wheel) for accuracy:
   within a few pixels is good.
5. Do the same for the next points.

Tips:
- Accuracy matters more than quantity. Leave a point out of an image where you aren't sure.
- Points 1–3 are the most important, because they're the clearest in every view.

## 5. Save and hand back

- **Save** (Ctrl+S) the copy in `work-rs-data2\photos2-cp\`.
- Close RealityScan, or leave it open but don't run alignment yourself.
- Tell Claude: "CPs done". Claude then runs:
  `python step4_realityscan.py iterate photos2-cp photos2-cp-final`
  That re-aligns, checks whether the components merged, then builds the mesh and texture.
  The model is then scaled to 95.9 m, cleaned and rendered.

If you do want to check it yourself first: *Alignment → Align Images* and see
whether the number of components drops. The helideck images should then be in
the largest component.
