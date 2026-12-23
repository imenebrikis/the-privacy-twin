"""Checks output/avatar.blend: rig deformation, weights, and a GLB round trip (temporary file)."""
import bpy, os, json, struct, tempfile, math
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def ok(n, c, i=""): print("CHECK", "PASS" if c else "FAIL", n, i, flush=True); return c
def pts(o):
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); m = e.to_mesh(); a = np.empty(len(m.vertices) * 3); m.vertices.foreach_get("co", a); e.to_mesh_clear(); return a.reshape(-1, 3)
bpy.ops.wm.open_mainfile(filepath=os.path.join(ROOT, "output", "avatar.blend"))
D = bpy.data.objects; rig = D["Armature"]; good = []
body = D["Avatar"]; w = np.array([sum(g.weight for g in v.groups) for v in body.data.vertices])
good.append(ok("every body vertex weighted", w.min() > .5, "min %.2f max %.2f" % (w.min(), w.max())))
P = pts(body); good.append(ok("height", abs(np.ptp(P[:, 2]) - 1.78) < .01, "%.3f m" % np.ptp(P[:, 2])))
cols = {c.name: [o.name for o in c.objects] for c in bpy.data.collections}; print("COLLECTIONS", cols)
good.append(ok("studio saved", bpy.context.scene.camera is not None and len([o for o in D if o.type == "LIGHT"]) == 4 and all(i.packed_file for i in bpy.data.images if i.source == "FILE"), "camera, 4 lights, textures packed"))
quads = np.mean([len(p.vertices) == 4 for p in body.data.polygons]); good.append(ok("body at least 95% quads", quads > .95, "%.1f%% of %d faces" % (quads * 100, len(body.data.polygons))))
for bone, objs in (("head", ("Hair", "Eyes", "Eyebrows", "Eyelashes")), ("upperarm_l", ("Avatar",)), ("thigh_r", ("Avatar",))):
    b = {n: pts(D[n]) for n in objs}; pb = rig.pose.bones[bone]; pb.rotation_mode = "XYZ"; pb.rotation_euler = (math.radians(20), 0, 0); bpy.context.view_layer.update()
    mv = {n: float(np.abs(pts(D[n]) - b[n]).max()) for n in objs}; pb.rotation_euler = (0, 0, 0); bpy.context.view_layer.update()
    good.append(ok("bone moves " + bone, all(v > .01 for v in mv.values()), {k: round(v, 3) for k, v in mv.items()}))
v1 = os.path.join(ROOT, "versions", "v1", "output", "avatar.blend")
if os.path.exists(v1):                                     # nothing but the face may drift from version 1
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    rest = {b.name: np.array(b.head_local) for b in rig.data.bones}; tree = BVHTree.FromPolygons([Vector(q) for q in P], [list(f.vertices) for f in body.data.polygons])
    with bpy.data.libraries.load(v1) as (a, b): b.objects = ["Avatar", "Armature"]
    o1, r1 = b.objects; Q = np.array([v.co for v in o1.data.vertices]); dist = np.array([tree.find_nearest(Vector(q))[3] for q in Q]) * 1000
    move = {b_.name: np.linalg.norm(rest[b_.name] - np.array(b_.head_local)) * 1000 for b_ in r1.data.bones}; low = Q[:, 2] < rest["neck_01"][2]
    good.append(ok("same skeleton as v1", set(move) == set(rest) and max(move.values()) < 3, "largest joint shift %.2f mm" % max(move.values())))
    good.append(ok("same body shape as v1", np.percentile(dist[low], 99) < 6, "median %.2f mm, 99%% under %.1f mm, max %.1f mm; head max %.1f mm" % (np.median(dist[low]), np.percentile(dist[low], 99), dist[low].max(), dist[~low].max())))
    for o_ in (o1, r1): bpy.data.objects.remove(o_)
p = os.path.join(tempfile.mkdtemp(), "avatar.glb")
for o in bpy.context.view_layer.objects: o.select_set(o.name in bpy.data.collections["AVATAR"].all_objects)      # studio is never exported
bpy.ops.export_scene.gltf(filepath=p, use_selection=True, export_format="GLB", export_skins=True, export_morph=False, export_image_format="JPEG", export_jpeg_quality=88)
with open(p, "rb") as f: f.seek(12); n = struct.unpack("<I4s", f.read(8))[0]; g = json.loads(f.read(n))
print("GLB materials", [(m["name"], m.get("alphaMode", "OPAQUE"), sorted(m.get("pbrMetallicRoughness", {})), "normalTexture" in m) for m in g["materials"]])
print("GLB images", [(i.get("name"), i.get("mimeType"), g["bufferViews"][i["bufferView"]]["byteLength"] // 1024) for i in g["images"]])
print("GLB extensions", g.get("extensionsUsed"))
good.append(ok("GLB size under 10 MB", os.path.getsize(p) < 10e6, "%.1f MB" % (os.path.getsize(p) / 1e6)))
good.append(ok("all materials textured", all("baseColorTexture" in m["pbrMetallicRoughness"] for m in g["materials"])))
bpy.ops.wm.read_homefile(use_empty=True); bpy.ops.import_scene.gltf(filepath=p)
arm = [o for o in bpy.data.objects if o.type == "ARMATURE"]; ms = [o for o in bpy.data.objects if o.type == "MESH" and o.parent in arm]
good.append(ok("GLB re-imports with skeleton", len(arm) == 1 and len(arm[0].data.bones) == 53 and len(ms) == 5, [o.name for o in ms]))
zs = np.concatenate([(np.array(o.matrix_world)[:3, :3] @ pts(o).T).T[:, 2] for o in ms if o.name.startswith("Avatar")]); good.append(ok("height after re-import", abs(np.ptp(zs) - 1.78) < .01, "%.3f" % np.ptp(zs)))
os.remove(p); print("RESULT", "ALL PASS" if all(good) else "FAILURES")
