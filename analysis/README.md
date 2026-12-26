# analysis/

Measuring, checking and one-off inspection scripts written while building the VL Turva model
(BA12 frame, metres: x toward the bow, y port +, z up). Most take photo names, boxes or points on
the command line and write a JPEG to look at. Run them from the project root with `PYTHONPATH=.`.

Frequently used:

- `tri_tool.py` - gridded photo crops with projected 3D points (`grid`), projection (`proj`),
  triangulation from pixel picks (`tri`), ray/plane hits (`ray`), 3D lines (`line`), overlays (`draw`).
- `tex_render.py` - render the textured Rhino `.bin` meshes from any angle, before/after pairs.
- `mesh_sections.py` - x/y/z sections of OBJ meshes.
- `boxview.py`, `find_views.py`, `crane_scan2.py` - which photos see a box, best first.
- `cylfit2.py`, `cylovl.py` - fit or overlay vertical cylinders (pedestals) on photos.
- `rhino_*.py` - small scripts sent to Rhino with `tools_rhino_send.py` (layer state, show/hide).

Older copies kept for reference: `tools_shipsdf_before_*.py`, `tools_shipsdf_run8.py`, `tools_shipsdf_run9.py`.
