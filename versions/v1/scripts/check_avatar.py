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
quads = np.mean([len(p.vertices) == 4 for p in body.data.polygons]); good.append(ok("body all quads", quads == 1, "%d faces" % len(body.data.polygons)))
for bone, objs in (("head", ("Hair", "Eyes", "Eyebrows", "Eyelashes")), ("upperarm_l", ("Avatar",)), ("thigh_r", ("Avatar",))):
    b = {n: pts(D[n]) for n in objs}; pb = rig.pose.bones[bone]; pb.rotation_mode = "XYZ"; pb.rotation_euler = (math.radians(20), 0, 0); bpy.context.view_layer.update()
    mv = {n: float(np.abs(pts(D[n]) - b[n]).max()) for n in objs}; pb.rotation_euler = (0, 0, 0); bpy.context.view_layer.update()
    good.append(ok("bone moves " + bone, all(v > .01 for v in mv.values()), {k: round(v, 3) for k, v in mv.items()}))
p = os.path.join(tempfile.mkdtemp(), "avatar.glb")
bpy.ops.export_scene.gltf(filepath=p, export_format="GLB", export_skins=True, export_morph=False, export_image_format="JPEG", export_jpeg_quality=88)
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
