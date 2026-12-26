# VL Turva photogrammetry tools

Tools that build a 3D model of the Finnish offshore patrol vessel Turva (95.9 m) from public videos and photos, helped by
control points clicked by hand. The model itself is finished in Rhino.

**Code only.** Photos, video frames, masks, camera solutions, meshes and textures are not in this repository. The photos and
videos belong to their makers.

This is a working folder, not a finished product: next to the tools there are many small scripts that were written to answer
one question (`analysis/`), and older copies that were kept for comparison.

## The route in use now

| Step | Tools | What happens |
|---|---|---|
| 1. Frames and masks | `step1_download.py`, `step2_frames.py`, `step3_masks.py`, `tools_photo_masks.py` | Videos to sharp frames; the ship is cut out in every picture (YOLO + SAM 2) |
| 2. Control points | `work-rs-data2/points_tool/points_tool.py` | Click the same detail of the ship in many photos |
| 3. Cameras | `step4_anchored_ba.py`, then `tools_ship_ba.py` | Bundle adjustment anchored on the clicks, then on details matched between all videos |
| 4. Extra points | `tools_ship_points.py`, `tools_ship_dense.py`, `tools_ship_air.py`, `tools_ship_sight.py`, `tools_ship_through.py` | Many checked surface points, and lines of sight that prove where the ship is open |
| 5. Masks | `tools_ship_masks_tight.py`, `tools_ship_masks_agree.py` | Mask edges moved to the real edge; pixels on which the photos contradict each other become "unknown" |
| 6. Surface | `tools_shipsdf.py` | A neural signed distance field, fitted to all photos at once |
| 7. Mesh and texture | `tools_shipsdf_fine.py`, `tools_shipsdf_texture.py` | Fine mesh, texture baked from the sharpest photos |
| 8. Parts | `tools_part_masks.py`, `tools_shipsdf_object_next.py`, `tools_shipsdf_parts.py`, `tools_shipsdf_tex_parts.py` | Cranes, davits and the lifeboat get a run of their own and are put into the ship |
| 9. Rhino | `rhino_listener.py` (runs in Rhino 7), `tools_rhino_send.py`, `tools_shipsdf_tex_rhino.py` | Puts the result in the open Rhino document, on a layer of its own |

`tools_ship_rs.py` makes the whole ship in RealityScan from the same cameras and points, as a comparison.

Most tools explain themselves in the text at the top of the file.

## Setup

Windows, Python 3 with a CUDA build of PyTorch, an NVIDIA card (16 GB for the whole ship).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
winget install Gyan.FFmpeg
```

- **Paths:** scripts that need a full path use `C:\Projects\Turva-Photogrammetry`. Put the folder there, or replace that text.
- Scripts in `analysis/` are started from the project folder with `PYTHONPATH=.`
- **RealityScan** (optional): set `RS_EXE` to your `RealityScan.exe`.
- Rhino, RealityScan, Metashape, COLMAP and OpenMVS are separate programs with their own licences.

## Frames: the ship, its axes and units

Metres; x toward the bow, y to port, z up. Rhino files are in millimetres.

## Older routes

These came first and still work on their own, but the route above gives the better model.

### Metashape

```powershell
.\.venv\Scripts\python.exe step1_download.py
.\.venv\Scripts\python.exe step2_frames.py
.\.venv\Scripts\python.exe step3_masks.py
.\.venv\Scripts\python.exe step4_metashape.py align
.\.venv\Scripts\python.exe step4_metashape.py mesh
```

- After step 3, look through `data/contact_sheets/` (one image per shot). If a shot shows another ship, add its name to
  `REJECT_SHOTS` in `config.py` and run step 3 again.
- After `align`, check the sparse cloud in `work/turva.psx`. The script prints how many frames of each shot were placed.
- Results: `work/export/turva.obj`, `turva_tiepoints.ply`, `turva_report.pdf`.

### COLMAP and OpenMVS, without Metashape

```powershell
.\.venv\Scripts\python.exe step4_align.py --work .\work-native-align
.\.venv\Scripts\python.exe step4_hybrid.py prepare --source .\work-native-align\source --work .\work-native-dense
.\.venv\Scripts\python.exe step4_hybrid.py reconstruct --work .\work-native-dense
```

Use a fresh work folder for each run, and a path with a drive letter for OpenMVS. `--cpu` runs without a graphics card.

### From control points

```powershell
.\.venv\Scripts\python.exe step4_control_mesh.py prepare --work .\work-rs-data2\control-mesh
.\.venv\Scripts\python.exe step4_control_mesh.py reconstruct --work .\work-rs-data2\control-mesh
```

`camera-report.json` lists the accepted, refined and skipped cameras. Photos without a known camera need at least eight
well-spread clicks and must pass a check on clicks that were held back.
