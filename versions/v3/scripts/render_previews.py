"""Studio previews of output/avatar.blend. Args: view names (front side back face threequarter), default all."""
import bpy, os, sys, math
from mathutils import Vector
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.environ.get("AVATAR_DIR", os.path.join(ROOT, "output"))          # set to versions/v1/output to render an older version
bpy.ops.wm.open_mainfile(filepath=os.path.join(BASE, "avatar.blend"))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.dont_write_bytecode = True
import studio
if "Light Pivot" not in bpy.data.objects: studio.setup()                    # versions saved before the studio scene existed
s = bpy.context.scene; O = bpy.data.objects; cam, piv, sweep = O["Camera"], O["Light Pivot"], O["Backdrop"]
H = max(v.co.z for v in O["Avatar"].data.vertices); ev = [v.co for v in O["Eyes"].data.vertices]
eye = Vector([(min(c[i] for c in ev) + max(c[i] for c in ev)) / 2 for i in range(3)])
VIEWS = dict(front=(0, 0, 0), side=(90, 0, 0), back=(180, 0, 0), threequarter=(35, 0, 0), face=(0, 1, 0), face34=(38, 1, 0), faceside=(90, 1, 0), faceback=(150, 1, 0))
# close-ups for inspection: angle, then target (x, y, z) and the height of the framed area in metres
CLOSE = dict(z_hip=(0, (0, 0, .95), .55), z_hipside=(90, (0, 0, .95), .55), z_hip34=(40, (0, 0, .95), .55), z_knee=(0, (0, 0, .50), .42), z_arm=(65, (.12, 0, 1.36), .34), z_eyes=(0, (0, 0, eye.z), .15), z_mouth=(0, (0, 0, eye.z - .075), .09), z_line=(20, (0, 0, eye.z + .06), .17))
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if "draft" in args: args.remove("draft"); s.render.resolution_percentage = 70; s.eevee.taa_render_samples = 24
for n in args or ["front", "side", "back", "face"]:
    a, close, _ = VIEWS.get(n) or (CLOSE[n][0], 0, 0); r = math.radians(a)
    tgt = Vector((0, eye.y + 0.05, eye.z - 0.035)) if close else Vector((0, 0, H / 2))
    dist = 1.35 if close else 6.2; cam.data.lens = 95 if close else 112
    cam.location = tgt + Vector((math.sin(r) * dist, -math.cos(r) * dist, 0.0 if close else 0.15)); cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
    if n in CLOSE:
        tgt = Vector(CLOSE[n][1]); dist = 3.0; cam.data.lens = 36 * 3.0 / CLOSE[n][2]
        cam.location = tgt + Vector((math.sin(r) * dist, -math.cos(r) * dist, 0)); cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
    piv.rotation_euler.z = r * (1 if a in (90, 180, 150) else 0.4)
    sweep.rotation_euler.z = r
    s.render.resolution_x, s.render.resolution_y = (900, 900) if n in CLOSE else (900, 1080) if close else (900, 1500)
    s.render.filepath = os.path.join(BASE, os.environ.get("PREVIEW_DIR", "previews"), n + ".png"); bpy.ops.render.render(write_still=True); print("RENDERED", n, flush=True)
