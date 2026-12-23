"""Compatibility check: MPFB body + rig + skin + hair + GLB round trip in this Blender."""
import bpy, os, time, tempfile
from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.targetservice import TargetService
from bl_ext.user_default.mpfb.services.locationservice import LocationService
t0 = time.time()
def ok(name, cond, info=""):
    print("TEST", "PASS" if cond else "FAIL", name, info, "%.1fs" % (time.time() - t0), flush=True)
    assert cond, name
bpy.ops.wm.read_homefile(use_empty=True)
D = LocationService.get_user_data()
m = TargetService.get_default_macro_info_dict(); m["gender"] = 0.0
h = HumanService.create_human(macro_detail_dict=m)
ok("create human", h and len(h.data.vertices) > 13000, (h.name, len(h.data.vertices), "height %.3f" % h.dimensions.z))
TargetService.load_target(h, TargetService.target_full_path("head-oval"), weight=0.5)
ok("shape target", any("head-oval" in k.name for k in h.data.shape_keys.key_blocks))
rig = HumanService.add_builtin_rig(h, "game_engine")
ok("rig", rig and len(rig.data.bones) > 20, [b.name for b in rig.data.bones])
HumanService.set_character_skin(os.path.join(D, "skins/young_caucasian_female_special_suit/young_caucasian_female_special_suit.mhmat"), h, skin_type="MAKESKIN", material_instances=False)
ok("skin", len(h.data.materials) == 1, [x.name for x in h.data.materials])
for sub, f in (("hair", "ponytail01"), ("eyes", "high-poly"), ("eyebrows", "eyebrow001"), ("eyelashes", "eyelashes01")):
    o = HumanService.add_mhclo_asset(os.path.join(D, sub, f, f + ".mhclo"), h, asset_type=sub, subdiv_levels=0)
    ok(sub, o and len(o.data.vertices) > 0, (len(o.data.vertices), len(o.vertex_groups)))
print("MODS", [(x.name, x.type) for x in h.modifiers])
p = os.path.join(tempfile.mkdtemp(), "t.glb")
bpy.ops.export_scene.gltf(filepath=p, export_format="GLB", export_morph=False, export_skins=True)
ok("glb export", os.path.getsize(p) > 100000, "%.1f MB" % (os.path.getsize(p) / 1e6))
bpy.ops.wm.read_homefile(use_empty=True)
bpy.ops.import_scene.gltf(filepath=p)
ok("glb reimport", any(o.type == "ARMATURE" for o in bpy.data.objects) and len(bpy.data.meshes) >= 5, [(o.name, o.type) for o in bpy.data.objects][:9])
print("ALL PASS")
