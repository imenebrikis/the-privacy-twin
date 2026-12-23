"""Organises the avatar into collections and adds the camera, soft lighting and backdrop."""
import bpy, bmesh, math
from mathutils import Vector

GROUPS = {"01 Body": ["Avatar"], "02 Hair": ["Hair"], "03 Eyes and Brows": ["Eyes", "Eyelashes", "Eyebrows"], "04 Armature": ["Armature"]}

def aim(o, t): o.rotation_euler = (Vector(t) - o.location).to_track_quat("-Z", "Y").to_euler()

def setup():
    s = bpy.context.scene; s.name = "NOIR ATELIER"
    def col(name, parent):
        c = bpy.data.collections.new(name); parent.children.link(c); return c
    av, st = col("AVATAR", s.collection), col("STUDIO (not exported)", s.collection)
    def move(o, c):
        for x in list(o.users_collection): x.objects.unlink(o)
        c.objects.link(o)
    for g, names in GROUPS.items():
        c = col(g, av)
        for n in names: move(bpy.data.objects[n], c)
    lights, camera, back = col("05 Lighting", st), col("06 Camera", st), col("07 Backdrop", st)
    piv = bpy.data.objects.new("Light Pivot", None); piv.empty_display_size = .15; lights.objects.link(piv)
    for name, loc, t, size, power, c in (("Key Light", (-1.9, -2.6, 2.6), (0, 0, 1.25), 4.6, 118, (1, .96, .92)), ("Fill Light", (2.6, -2.0, 1.7), (0, 0, 1.1), 3.2, 44, (.93, .96, 1)),
                                         ("Rim Light", (1.2, 2.6, 2.5), (0, 0, 1.4), 2.2, 48, (1, 1, 1)), ("Front Light", (.2, -3.4, 1.5), (0, 0, 1.3), 2.4, 20, (1, 1, 1))):
        d = bpy.data.lights.new(name, "AREA"); d.size, d.energy, d.color = size, power, c; d.use_shadow_jitter = True
        d.specular_factor = {"Front Light": 0.0, "Fill Light": 0.35}.get(name, 1.0)
        o = bpy.data.objects.new(name, d); lights.objects.link(o); o.location = loc; aim(o, t); o.parent = piv
    w = bpy.data.worlds.new("Studio World"); s.world = w; bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (.80, .78, .76, 1); bg.inputs[1].default_value = .35
    bm = bmesh.new(); prof = [(-9, 0), (2.2, 0)] + [(2.2 + 1.8 * math.sin(a), 1.8 - 1.8 * math.cos(a)) for a in [math.pi / 2 * i / 16 for i in range(1, 17)]] + [(4.0, 9)]
    rows = [[bm.verts.new((x, y, z)) for y, z in prof] for x in (-14, 14)]
    for i in range(len(prof) - 1): bm.faces.new((rows[0][i], rows[1][i], rows[1][i + 1], rows[0][i + 1])).smooth = True
    me = bpy.data.meshes.new("Backdrop"); bm.to_mesh(me); bm.free(); o = bpy.data.objects.new("Backdrop", me); back.objects.link(o); o.hide_select = True
    m = bpy.data.materials.new("Studio Backdrop"); b = m.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.60, .575, .55, 1); b.inputs["Roughness"].default_value = .9; me.materials.append(m)
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera")); camera.objects.link(cam); s.camera = cam
    cam.data.lens = 112; cam.location = (0, -6.2, 1.04); aim(cam, (0, 0, .89))
    s.render.engine = "BLENDER_EEVEE"; s.eevee.taa_render_samples = 48; s.render.resolution_x, s.render.resolution_y = 900, 1500
    s.view_settings.view_transform = "AgX"; s.view_settings.look = "AgX - Medium High Contrast"
    rig = bpy.data.objects["Armature"]; rig.data.display_type = "STICK"; rig.show_in_front = True

def viewports():
    """Open on the camera view with real materials and the studio lights."""
    for scr in bpy.data.screens:
        for a in scr.areas:
            if a.type != "VIEW_3D": continue
            sp = a.spaces[0]; sp.region_3d.view_perspective = "CAMERA"; sp.shading.type = "MATERIAL"
            sp.shading.use_scene_lights = True; sp.shading.use_scene_world = True; sp.lens = 80; sp.clip_start = .01
            sp.region_3d.view_camera_zoom = 25; ov = sp.overlay; ov.show_extras = ov.show_floor = ov.show_axis_x = ov.show_axis_y = ov.show_cursor = False
    for o in bpy.context.view_layer.objects: o.select_set(o.name == "Armature")
    bpy.context.view_layer.objects.active = bpy.data.objects["Armature"]
