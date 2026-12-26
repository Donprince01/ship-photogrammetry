"""Render an OBJ with its texture from a few fixed viewpoints (Blender 3.x, background mode).

usage:
  blender -b --python tools_render_blender.py -- <model.obj> <out_prefix>
Writes <out_prefix>_<view>.png for views: starboard, port, top, quarter.
Model frame: metres, X = bow, Z = up (as produced by tools_finalize.py).
"""
import math
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, prefix = argv[0], argv[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.obj(filepath=src, axis_forward="Y", axis_up="Z")
objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]

scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "FLAT"
scene.display.shading.color_type = "TEXTURE"
scene.render.resolution_x, scene.render.resolution_y = 1600, 900
scene.render.film_transparent = False
world = bpy.data.worlds.new("w")
scene.world = world
world.color = (1, 1, 1)

cam_data = bpy.data.cameras.new("cam")
cam_data.type = "ORTHO"
cam_data.ortho_scale = 80
cam = bpy.data.objects.new("cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

target = Vector((0, 0, 10))
views = {
    "starboard": Vector((0, -100, 10)),
    "port": Vector((0, 100, 10)),
    "top": Vector((0, 0.01, 120)),
    "quarter": Vector((-70, -70, 50)),
}
if len(argv) > 2 and argv[2] == "autofit":
    # arbitrary-frame model: frame the bounding box from the six axis directions
    pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    target = (lo + hi) / 2
    size = max(hi - lo)
    cam_data.ortho_scale = size * 1.15
    d = size * 2
    views = {"+x": target + Vector((d, 0, 0)), "-x": target - Vector((d, 0, 0)),
             "+y": target + Vector((0, d, 0)), "-y": target - Vector((0, d, 0)),
             "+z": target + Vector((0, 0.001, d)), "-z": target - Vector((0, -0.001, d))}
    print("bbox size", tuple(round(c, 3) for c in (hi - lo)))
for name, pos in views.items():
    cam.location = pos
    direction = target - pos
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = f"{prefix}_{name}.png"
    bpy.ops.render.render(write_still=True)
print("rendered", len(objs), "objects")
