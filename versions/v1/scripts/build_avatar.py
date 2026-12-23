"""Builds the NOIR ATELIER avatar with MPFB.
Writes output/avatar_master.blend (MPFB sliders intact) and output/avatar.blend (clean, export-ready).
Run: scripts/blender.sh scripts/build_avatar.py
"""
import bpy, bmesh, os, sys
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.targetservice import TargetService
from bl_ext.user_default.mpfb.services.locationservice import LocationService

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.dont_write_bytecode = True
import hair as hairlib
OUT, TEX = os.path.join(ROOT, "output"), os.path.join(ROOT, "output", "textures")
os.makedirs(TEX, exist_ok=True)
DATA = LocationService.get_user_data()

# ---------------------------------------------------------------- design knobs
HEIGHT = 1.78
MACRO = dict(gender=0.0, age=0.54, muscle=0.55, weight=0.42, proportions=0.80, height=0.630, cupsize=0.40, firmness=0.65,
             race=dict(caucasian=0.55, asian=0.25, african=0.20))
# name -> weight. "*" expands to the left and right version.
SHAPE = {
    "head-oval": 0.60, "head-fat-decr": 0.30, "head-scale-horiz-decr": 0.20,
    "*-cheek-bones-incr": 0.55, "*-cheek-volume-decr": 0.30, "*-cheek-trans-up": 0.20,
    "chin-width-decr": 0.55, "chin-bones-decr": 0.35, "chin-height-decr": 0.10,
    "nose-scale-horiz-decr": 0.35, "nose-point-width-decr": 0.30, "nose-hump-decr": 0.25, "nose-scale-vert-decr": 0.15, "nose-base-up": 0.15, "nose-width2-decr": 0.20,
    "mouth-upperlip-volume-incr": 0.45, "mouth-lowerlip-volume-incr": 0.45, "mouth-angles-up": 0.30, "mouth-scale-horiz-incr": 0.15, "mouth-cupidsbow-incr": 0.25,
    "*-eye-scale-incr": 0.18, "*-eye-corner2-up": 0.30, "*-eye-bag-decr": 0.40, "*-eye-height2-decr": 0.12,
    "eyebrows-angle-up": 0.45, "eyebrows-trans-up": 0.30,
    "neck-scale-vert-incr": 0.30, "neck-scale-horiz-decr": 0.25,
    "measure-waist-circ-decr": 0.15,
}
SKIN = "young_asian_female/young_lightskinned_female_diffuse3.png"
SKIN_TONE = (0.560, 0.325, 0.225)     # linear target, warm light-medium
LIPS = (0.36, 0.115, 0.10)
SUIT = (0.030, 0.029, 0.031)          # linear; matte soft black
HAIR_DARK, HAIR_LIGHT = (0.006, 0.0042, 0.0035), (0.075, 0.046, 0.032)
BROW, LASH, EYE = "eyebrow005", "eyelashes02", "brown"
N = 2048

# ---------------------------------------------------------------- helpers
def s2l(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def l2s(c): c = np.clip(c, 0, 1); return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
def smooth(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def read(path, n=N):
    img = bpy.data.images.load(path); img.scale(n, n)
    a = np.empty(n * n * 4, np.float32); img.pixels.foreach_get(a); bpy.data.images.remove(img)
    return a.reshape(n, n, 4).astype(np.float64)          # row 0 = v 0, display (sRGB) values

def write(name, rgb, alpha=None, data=False):
    n = rgb.shape[0]; a = np.ones((n, n, 4), np.float32); a[..., :3] = rgb
    if alpha is not None: a[..., 3] = alpha
    img = bpy.data.images.new(name, n, n, alpha=alpha is not None)
    if data: img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(a.ravel()); img.filepath_raw = os.path.join(TEX, name + ".png"); img.file_format = "PNG"; img.save()
    return img

def material(obj, name, color, orm=None, normal=None, rough=0.5, alpha=None, spec=0.5):
    """Plain Principled setup that glTF can represent. alpha: None, 'MASK' or 'BLEND'."""
    m = bpy.data.materials.new(name); nt = m.node_tree; b = nt.nodes["Principled BSDF"]
    def tex(img): t = nt.nodes.new("ShaderNodeTexImage"); t.image = img; return t
    c = tex(color); nt.links.new(c.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough; b.inputs["Specular IOR Level"].default_value = spec
    if orm:
        s = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(tex(orm).outputs["Color"], s.inputs[0])
        nt.links.new(s.outputs["Green"], b.inputs["Roughness"])
    if normal:
        k = nt.nodes.new("ShaderNodeNormalMap"); nt.links.new(tex(normal).outputs["Color"], k.inputs["Color"])
        nt.links.new(k.outputs["Normal"], b.inputs["Normal"])
    if alpha == "MASK":
        r = nt.nodes.new("ShaderNodeMath"); r.operation = "ROUND"
        nt.links.new(c.outputs["Alpha"], r.inputs[0]); nt.links.new(r.outputs[0], b.inputs["Alpha"])
    elif alpha == "BLEND":
        nt.links.new(c.outputs["Alpha"], b.inputs["Alpha"])
    m.surface_render_method = "DITHERED"
    m.use_backface_culling = alpha is None
    obj.data.materials.clear(); obj.data.materials.append(m)
    obj.data.polygons.foreach_set("material_index", np.zeros(len(obj.data.polygons), np.int32))

def raster(me, attrs):
    """Interpolate per-vertex attributes (V,k) over the UV map. Returns (N,N,k) and a coverage mask."""
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    loops = np.empty(nt * 3, np.int64); me.loop_triangles.foreach_get("loops", loops)
    vi = np.empty(len(me.loops), np.int64); me.loops.foreach_get("vertex_index", vi)
    uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2) * N - 0.5
    out = np.zeros((N, N, attrs.shape[1])); cov = np.zeros((N, N), bool)
    for l in loops.reshape(-1, 3):
        p, a = uv[l], attrs[vi[l]]
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int) - 1, 0); x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + 2, N)
        d = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1])
        if abs(d) < 1e-9 or x1 <= x0 or y1 <= y0: continue
        X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        w1 = ((X - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (Y - p[0, 1])) / d
        w2 = ((p[1, 0] - p[0, 0]) * (Y - p[0, 1]) - (X - p[0, 0]) * (p[1, 1] - p[0, 1])) / d
        w0 = 1 - w1 - w2; ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        yy, xx = Y[ins], X[ins]
        out[yy, xx] = w0[ins][:, None] * a[0] + w1[ins][:, None] * a[1] + w2[ins][:, None] * a[2]; cov[yy, xx] = True
    for _ in range(8):                                    # bleed past UV seams
        for ax, s in ((0, 1), (0, -1), (1, 1), (1, -1)):
            c2 = np.roll(cov, s, ax) & ~cov; out[c2] = np.roll(out, s, ax)[c2]; cov = cov | c2
    return out, cov

def blur(a, k):
    for ax in (0, 1):
        c = np.cumsum(np.concatenate([np.take(a, range(-k - 1, 0), ax), a, np.take(a, range(0, k), ax)], ax), ax)
        n = a.shape[ax]; a = (np.take(c, range(2 * k + 1, 2 * k + 1 + n), ax) - np.take(c, range(0, n), ax)) / (2 * k + 1)
    return a

def coords(o):
    c = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("co", c); return c.reshape(-1, 3)

# ---------------------------------------------------------------- 1. body and face
bpy.ops.wm.read_homefile(use_empty=True)
def make(height):
    m = TargetService.get_default_macro_info_dict(); m.update(MACRO); m["height"] = height
    o = HumanService.create_human(macro_detail_dict=m)
    for k, w in SHAPE.items():
        for t in ([k.replace("*", s) for s in "lr"] if "*" in k else [k]):
            p = TargetService.target_full_path(t); assert p, "missing target " + t
            TargetService.load_target(o, p, weight=w)
    return o
def body_height(o):
    g = o.vertex_groups["body"].index
    ids = [v.index for v in o.data.vertices if any(x.group == g for x in v.groups)]
    ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get())      # includes shape keys
    kb = o.data.shape_keys.key_blocks; base = np.empty(len(o.data.vertices) * 3); kb[0].data.foreach_get("co", base); mix = base.copy()
    for k in kb[1:]:
        c = np.empty_like(base); k.data.foreach_get("co", c); mix += k.value * (c - base)
    z = mix.reshape(-1, 3)[ids, 2]; return z.max() - z.min()
mid = MACRO["height"]
for _ in range(5):                                        # solve the height slider for the target height
    h = make(mid); got = body_height(h)
    if abs(got - HEIGHT) < 0.003: break
    mid += (HEIGHT - got) / 0.75; bpy.data.objects.remove(h)
else: raise RuntimeError("height did not converge")
print("BUILD height %.3f m at slider %.3f" % (body_height(h), mid))
h.name = "Avatar"

# ---------------------------------------------------------------- 2. rig and parts
rig = HumanService.add_builtin_rig(h, "game_engine")
parts = {}
for sub, f in (("eyes", "high-poly"), ("eyebrows", BROW), ("eyelashes", LASH)):
    parts[sub] = HumanService.add_mhclo_asset(os.path.join(DATA, sub, f, f + ".mhclo"), h, asset_type=sub, subdiv_levels=0)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "avatar_master.blend"), compress=True)

# ---------------------------------------------------------------- 3. clean export mesh
TargetService.bake_targets(h)
for m in [m for m in h.modifiers if m.type == "MASK"]: h.modifiers.remove(m)
g = h.vertex_groups["body"].index
keep = {v.index for v in h.data.vertices if any(x.group == g for x in v.groups)}
bm = bmesh.new(); bm.from_mesh(h.data); bm.verts.ensure_lookup_table()
bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index not in keep], context="VERTS"); bm.to_mesh(h.data); bm.free()
bones = {b.name for b in rig.data.bones}
for vg in [v for v in h.vertex_groups if v.name not in bones]: h.vertex_groups.remove(vg)
arm = {h.vertex_groups[b].index for b in bones if b.startswith(("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky")) and b in h.vertex_groups}
W = np.array([sum(x.weight for x in v.groups if x.group in arm) for v in h.data.vertices])

# mannequin-smooth torso under the body layer
P = coords(h); neck = np.array(rig.data.bones["neck_01"].head_local); crotch = np.array(rig.data.bones["thigh_l"].head_local)
shoulder = np.array(rig.data.bones["upperarm_l"].head_local); H = P[:, 2].max()
E_ = np.empty(len(h.data.edges) * 2, np.int64); h.data.edges.foreach_get("vertices", E_); E_ = E_.reshape(-1, 2)
deg = np.bincount(E_.ravel(), minlength=len(P))[:, None]
chest = (P[:, 2] > crotch[2] + 0.15) & (P[:, 2] < shoulder[2]) & (np.abs(P[:, 0]) < 0.17) & (W < 0.3)
F = np.zeros(len(P))
for s in (1, -1):
    c = np.where(chest & (P[:, 0] * s > 0.04), P[:, 1], 9); tip = P[c.argmin()]
    F = np.maximum(F, 1 - smooth(0.022, 0.050, np.linalg.norm(P - tip, axis=1)))
navel = np.array([0, P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 2] - crotch[2] - 0.13) < 0.03), 1].min(), crotch[2] + 0.13])
F = np.maximum(F, 0.8 * (1 - smooth(0.02, 0.05, np.linalg.norm(P - navel, axis=1))))
Q = P.copy()
groin = np.array([0, P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 2] - crotch[2] + 0.03) < 0.03), 1].min(), crotch[2] - 0.04])
F = np.maximum(F, 0.8 * (1 - smooth(0.02, 0.06, np.linalg.norm(P - groin, axis=1))))
for _ in range(400):
    S = np.zeros_like(Q); np.add.at(S, E_[:, 0], Q[E_[:, 1]]); np.add.at(S, E_[:, 1], Q[E_[:, 0]])
    Q += (F * 0.6)[:, None] * (S / deg - Q)
h.data.vertices.foreach_set("co", Q.ravel()); h.data.update()
for o in (h, *parts.values()): o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), bool))

# ---------------------------------------------------------------- 4. textures
eye = sum((Vector(c) for c in parts["eyes"].bound_box), Vector()) / 8
hair, line, hair_mats, capf = hairlib.build(h, Q, eye, rig); parts["hair"] = hair
hb = BVHTree.FromPolygons([v.co for v in hair.data.vertices], [list(p.vertices) for p in hair.data.polygons][:capf])
near = np.array([(hb.find_nearest(Vector(v), 0.05)[3] or 0.05) if v[2] > neck[2] else 0.05 for v in Q])
R, cov = raster(h.data, np.column_stack([Q, near]))
x, y, z, nh = [R[..., i] for i in range(4)]
rng = np.random.default_rng(1)
neckline = neck[2] - 0.090 + 0.045 * smooth(neck[1] - 0.04, neck[1] + 0.05, y) + 11.0 * x ** 2
hem = crotch[2] - 0.17
armhole = np.minimum(shoulder[0] - 0.036 + 1.1 * np.maximum(shoulder[2] - 0.015 - z, 0) ** 1.5, 0.24)
aa = 0.0012
suit = (1 - smooth(-aa, aa, z - neckline)) * smooth(-aa, aa, z - hem) * (1 - smooth(-aa, aa, np.abs(x) - armhole)) * cov
suit = np.where(z > neck[2] + 0.02, 0, suit)

skin = s2l(read(os.path.join(DATA, "skins", SKIN))[..., :3])
c = cov[..., None].astype(float); low = blur(skin * c, 22) / np.maximum(blur(c, 22), 1e-3)     # even out blotchy limbs
brow_ = cov & (np.abs(z - eye.z - 0.045) < 0.012) & (np.abs(x) < 0.04) & (y < eye.y); tone = np.median(skin[brow_], 0)
print("BUILD forehead tone", tone.round(3), int(brow_.sum()))
above = line.above(x, y, z)
even = np.maximum(0.93 * (1 - smooth(neck[2] - 0.05, neck[2] + 0.05, z)), 0.9 * smooth(-0.030, -0.012, above) * (z > neck[2]))[..., None]
skin = skin * (1 + even * (tone * 0.95 / np.maximum(low, 0.02) - 1)) * (np.array(SKIN_TONE) / tone)
mouth = smooth(0.055, 0.062, eye.z - z) * (1 - smooth(0.092, 0.100, eye.z - z)) * (1 - smooth(0.026, 0.034, np.abs(x))) * (y < eye.y + 0.01)
red = skin[..., 0] / np.maximum(skin[..., 1], 1e-3) / (SKIN_TONE[0] / SKIN_TONE[1])
lip = (0.60 * mouth * smooth(1.10, 1.45, blur(red, 2)))[..., None]
skin = skin * (1 - lip) + np.array(LIPS) * (0.6 + 0.4 * skin.mean(-1, keepdims=True) / 0.3) * lip
lum = skin.mean(-1)
ab = above + 0.004 * (blur(rng.random((N, N)), 2) - 0.5)
scalp = np.where((z > neck[2] + 0.02) & cov, 0.9 * smooth(0.0, 0.010, ab) * (1 - smooth(0.007, 0.012, nh)), 0)
root = np.array(HAIR_DARK) * 0.8 + np.array(HAIR_LIGHT) * 0.2
col = skin * (1 - 0.95 * scalp[..., None]) + root * 0.95 * scalp[..., None]
col = col * (1 - suit[..., None]) + np.array(SUIT) * suit[..., None]
detail = lum / np.maximum(blur(lum, 12), 1e-3)
rough = np.clip(0.50 - 0.25 * (detail - 1), 0.38, 0.62)
rough = rough * (1 - suit) + 0.80 * suit; rough = rough * (1 - scalp) + 0.6 * scalp
hgt = np.clip(detail - blur(detail, 3), -0.15, 0.15) * (1 - suit) * (1 - scalp)
k = 1.6; nx = -k * (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)); ny = -k * (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0))
nrm = np.dstack([nx, ny, np.ones_like(nx)]); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
material(h, "Skin", write("body_color", l2s(col)), write("body_orm", np.dstack([np.ones_like(rough), rough, np.zeros_like(rough)]), data=True),
         write("body_normal", nrm * 0.5 + 0.5, data=True))

def tinted(sub, f, name, n, dark, light, gamma=1.0):
    t = read(os.path.join(DATA, sub, f, name), n); L = s2l(t[..., :3]).mean(-1); a = t[..., 3]
    ref = np.percentile(L[a > 0.5], 96); L = np.clip(L / ref, 0, 1) ** gamma
    return l2s(np.array(dark) + L[..., None] * (np.array(light) - np.array(dark))), a
c, a, n_ = hairlib.strand_texture(N, HAIR_DARK, HAIR_LIGHT)
hc, hn = write("hair_color", l2s(c), a), write("hair_normal", n_ * 0.5 + 0.5, data=True)
material(hair, "HairEdge", hc, normal=hn, rough=0.42, alpha="BLEND", spec=0.45); edge = hair.data.materials[0]
material(hair, "Hair", hc, normal=hn, rough=0.40, spec=0.45); hair.data.materials.append(edge)
hair.data.polygons.foreach_set("material_index", hair_mats)
c, a = tinted("eyebrows", BROW, BROW + ".png", 512, HAIR_DARK, (0.045, 0.028, 0.02))
material(parts["eyebrows"], "Eyebrows", write("brow_color", c, a), rough=0.7, alpha="BLEND", spec=0.2)
t = read(os.path.join(DATA, "eyelashes", LASH, LASH + ".png"), 512)
material(parts["eyelashes"], "Eyelashes", write("lash_color", np.full((512, 512, 3), 0.03), t[..., 3]), rough=0.8, alpha="BLEND", spec=0.1)
t = read(os.path.join(DATA, "eyes", "materials", EYE + "_eye.png"), 1024)
e = s2l(t[..., :3]); g_ = e.mean(-1, keepdims=True); e = np.clip((g_ + 0.62 * (e - g_)) * np.array((0.95, 1.0, 0.98)), 0, 1)
material(parts["eyes"], "Eyes", write("eye_color", l2s(e), t[..., 3]), rough=0.06, alpha="BLEND")
for n_, o in (("Hair", parts["hair"]), ("Eyebrows", parts["eyebrows"]), ("Eyelashes", parts["eyelashes"]), ("Eyes", parts["eyes"]), ("Armature", rig)): o.name = n_
bpy.data.orphans_purge(do_recursive=True)
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "avatar.blend"), compress=True)
tris = {o.name: sum(len(p.vertices) - 2 for p in o.data.polygons) for o in bpy.data.objects if o.type == "MESH"}
print("BUILD tris", tris, sum(tris.values()), "| bones", len(bones), "| neck", neck.round(3), "crotch", crotch.round(3), "shoulder", shoulder.round(3))
