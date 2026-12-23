"""Studio previews of output/avatar.blend. Args: view names (front side back face threequarter), default all."""
import bpy, os, sys, math
from mathutils import Vector
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bpy.ops.wm.open_mainfile(filepath=os.path.join(ROOT, "output", "avatar.blend"))
s = bpy.context.scene; s.render.engine = "BLENDER_EEVEE"; s.eevee.taa_render_samples = 48
s.view_settings.view_transform = "AgX"; s.view_settings.look = "AgX - Medium High Contrast"
rig = bpy.data.objects["Armature"]; head = rig.data.bones["head"]; H = max(v.co.z for v in bpy.data.objects["Avatar"].data.vertices)
eye = sum((Vector(c) for c in bpy.data.objects["Eyes"].bound_box), Vector()) / 8
w = bpy.data.worlds.new("Studio"); s.world = w; bg = w.node_tree.nodes.get("Background"); bg.inputs[0].default_value = (0.80, 0.78, 0.76, 1); bg.inputs[1].default_value = 0.35
def mat(c):
    m = bpy.data.materials.new("bg"); b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (*c, 1); b.inputs["Roughness"].default_value = 0.9; return m
import bmesh                                              # seamless studio sweep, rotates with the camera
bm = bmesh.new(); prof = [(-9, 0), (2.2, 0)] + [(2.2 + 1.8 * math.sin(a), 1.8 - 1.8 * math.cos(a)) for a in [math.pi / 2 * i / 16 for i in range(1, 17)]] + [(4.0, 9)]
rows = [[bm.verts.new((x, y, z)) for y, z in prof] for x in (-14, 14)]
for i in range(len(prof) - 1): bm.faces.new((rows[0][i], rows[1][i], rows[1][i + 1], rows[0][i + 1])).smooth = True
me = bpy.data.meshes.new("sweep"); bm.to_mesh(me); sweep = bpy.data.objects.new("sweep", me); s.collection.objects.link(sweep); me.materials.append(mat((0.60, 0.575, 0.55)))
def light(loc, target, size, power, col=(1, 1, 1)):
    d = bpy.data.lights.new("key", "AREA"); d.size = size; d.energy = power; d.color = col
    o = bpy.data.objects.new("key", d); s.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); o.parent = piv
piv = bpy.data.objects.new("pivot", None); s.collection.objects.link(piv)
light((-1.9, -2.6, 2.6), (0, 0, 1.25), 1.6, 115, (1, 0.96, 0.92)); light((2.6, -2.0, 1.7), (0, 0, 1.1), 2.2, 45, (0.93, 0.96, 1)); light((1.2, 2.6, 2.5), (0, 0, 1.4), 1.2, 65)
light((0.2, -3.4, 1.5), (0, 0, 1.3), 2.0, 28)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); s.collection.objects.link(cam); s.camera = cam
VIEWS = dict(front=(0, 0, 0), side=(90, 0, 0), back=(180, 0, 0), threequarter=(35, 0, 0), face=(0, 1, 0), face34=(38, 1, 0), faceside=(90, 1, 0), faceback=(150, 1, 0))
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if "draft" in args: args.remove("draft"); s.render.resolution_percentage = 70; s.eevee.taa_render_samples = 24
for n in args or ["front", "side", "back", "face"]:
    a, close, _ = VIEWS[n]; r = math.radians(a)
    tgt = Vector((0, eye.y + 0.05, eye.z - 0.035)) if close else Vector((0, 0, H / 2))
    dist = 1.35 if close else 6.2; cam.data.lens = 95 if close else 112
    cam.location = tgt + Vector((math.sin(r) * dist, -math.cos(r) * dist, 0.0 if close else 0.15)); cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
    piv.rotation_euler.z = r * (1 if a in (90, 180, 150) else 0.4)
    sweep.rotation_euler.z = r
    s.render.resolution_x, s.render.resolution_y = (900, 1080) if close else (900, 1500)
    s.render.filepath = os.path.join(ROOT, "output", "previews", n + ".png"); bpy.ops.render.render(write_still=True); print("RENDERED", n, flush=True)
