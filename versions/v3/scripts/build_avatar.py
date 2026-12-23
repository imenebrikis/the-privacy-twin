"""Builds the NOIR ATELIER avatar with MPFB.
Writes output/avatar_master.blend (MPFB sliders intact) and output/avatar.blend (clean, export-ready).
Run: scripts/blender.sh scripts/build_avatar.py
"""
import bpy, bmesh, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.targetservice import TargetService
from bl_ext.user_default.mpfb.services.locationservice import LocationService

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.dont_write_bytecode = True
import hair as hairlib, studio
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
    "*-cheek-bones-incr": 0.68, "*-cheek-volume-decr": 0.35, "*-cheek-trans-up": 0.20,
    "chin-width-decr": 0.32, "chin-bones-decr": 0.12, "chin-height-decr": 0.10, "chin-prominent-incr": 0.35,
    "nose-scale-horiz-decr": 0.35, "nose-point-width-decr": 0.38, "nose-point-up": 0.35, "nose-hump-decr": 0.40, "nose-scale-vert-decr": 0.15, "nose-base-up": 0.15, "nose-width2-decr": 0.20,
    "mouth-upperlip-volume-incr": 0.45, "mouth-lowerlip-volume-incr": 0.45, "mouth-angles-up": 0.42, "mouth-scale-horiz-incr": 0.65, "mouth-cupidsbow-incr": 0.55, "mouth-upperlip-height-incr": 0.40, "mouth-lowerlip-ext-up": 0.35, "mouth-upperlip-ext-down": 0.25,
    "*-eye-scale-incr": 0.80, "*-eye-trans-out": 0.42, "*-eye-corner2-up": 0.30, "*-eye-bag-decr": 0.35,
    "eyebrows-angle-up": 0.32, "eyebrows-trans-up": 0.30,
    "neck-scale-vert-incr": 0.30, "neck-scale-horiz-decr": 0.25,
    "measure-waist-circ-decr": 0.15,
    # slight natural asymmetry
    "asym-brown-1-l": 0.55, "asym-eye-1-l": 0.35, "asym-cheek-1-r": 0.50, "asym-jaw-1-l": 0.35, "asym-mouth-1-r": 0.45, "asym-nose-2-l": 0.30,
}
SKIN = "young_asian_female/young_lightskinned_female_diffuse3.png"
SKIN_TONE = (0.560, 0.325, 0.225)     # linear target, warm light-medium
LIPS = (0.285, 0.085, 0.080)           # muted rose
SUIT = (0.030, 0.029, 0.031)          # linear; matte soft black
HAIR_DARK, HAIR_LIGHT = (0.006, 0.0042, 0.0035), (0.075, 0.046, 0.032)
BROW, LASH, EYE = "eyebrow004", "eyelashes02", "brown"
HAIR_EYE = (0.00105, -0.12591, 1.66430)   # the hairline is measured from here; fixed so that reshaping the eyes never moves the hair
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
bpy.ops.wm.read_homefile(use_factory_startup=True)          # keeps the normal Blender workspaces in the saved file
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
for c in list(bpy.data.collections): bpy.data.collections.remove(c)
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
el = np.linalg.norm(P[E_[:, 0]] - P[E_[:, 1]], axis=1); mel = (np.bincount(E_[:, 0], el, len(P)) + np.bincount(E_[:, 1], el, len(P))) / deg[:, 0]
def ball(c, r0, r1, amount=1.0): return amount * (1 - smooth(r0, r1, np.linalg.norm(P - c, axis=1)))
def relax(Q, F, steps, limit):
    """Laplacian smoothing weighted by F; no vertex moves further than limit."""
    T = Q.copy()
    for _ in range(steps):
        S = np.column_stack([np.bincount(E_[:, 0], T[E_[:, 1], i], len(T)) + np.bincount(E_[:, 1], T[E_[:, 0], i], len(T)) for i in range(3)]); T += (F * 0.6)[:, None] * (S / deg - T)
    d = T - Q; n = np.linalg.norm(d, axis=1, keepdims=True); return Q + d * np.minimum(1, limit / np.maximum(n, 1e-9))
F = np.zeros(len(P)); tips = []
for s in (1, -1):
    ids = np.where(chest & (P[:, 0] * s > 0.04) & (P[:, 1] < neck[1] - 0.05))[0]; c = P[ids[np.argsort(mel[ids])[:10]]].mean(0)   # densest rings of the mesh
    tip = P[np.where(chest & (P[:, 0] * s > 0.04), P[:, 1], 9).argmin()]; F = np.maximum(F, ball(tip, 0.022, 0.050)); tips.append((tip, c))
navel = np.array([0, P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 2] - crotch[2] - 0.13) < 0.03), 1].min(), crotch[2] + 0.13])
V = relax(P, np.maximum(F, ball(navel, 0.02, 0.05, 0.8)), 400, 0.05); Q = V.copy()             # version 1 shape
for tip, c in tips:        # lay one smooth surface over it: local quadratic fit of depth, 15 mm wide, vertices only move in depth
    r = np.minimum(np.linalg.norm(P - tip, axis=1), np.linalg.norm(P - c, axis=1)); near_ = np.where((r < 0.115) & chest)[0]; amount = 1 - smooth(0.045, 0.080, r)
    for i in np.where((amount > 0) & chest)[0]:
        d = (V[near_] - P[i])[:, [0, 2]]; w = np.sqrt(np.exp(-(d ** 2).sum(1) / (2 * 0.015 ** 2))) * mel[near_]
        A = np.column_stack([np.ones(len(d)), d, d ** 2, d[:, :1] * d[:, 1:]]); fit = np.linalg.lstsq(A * w[:, None], V[near_, 1] * w, rcond=None)[0][0]
        Q[i] = V[i] + amount[i] * (np.array([P[i, 0], fit, P[i, 2]]) - V[i])
groin = np.array([0, P[(np.abs(P[:, 0]) < 0.01) & (np.abs(P[:, 2] - crotch[2] + 0.03) < 0.03), 1].min(), crotch[2] - 0.04])
back = (1 - smooth(0.010, 0.032, np.abs(P[:, 0]))) * smooth(0.0, 0.03, P[:, 1]) * smooth(crotch[2] - 0.09, crotch[2] - 0.05, P[:, 2]) * (1 - smooth(crotch[2] + 0.05, crotch[2] + 0.10, P[:, 2]))
Q = relax(Q, np.maximum(ball(groin, 0.03, 0.065, 0.9), back), 300, 0.007)
h.data.vertices.foreach_set("co", Q.ravel()); h.data.update()

# split only the long torso and limb edges that made the outline look angular; weights and UVs are interpolated
bm = bmesh.new(); bm.from_mesh(h.data); bm.normal_update()
coarse = [f for f in bm.faces if f.calc_center_median().z < neck[2] + 0.03 and sum(e.calc_length() for e in f.edges) / len(f.edges) > 0.0125]
bmesh.ops.subdivide_edges(bm, edges=list({e for f in coarse for e in f.edges}), cuts=1, use_grid_fill=True, smooth=1.0)
bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4]); bm.to_mesh(h.data); bm.free(); h.data.update(); Q = coords(h)
# splitting alone keeps the old folds: Taubin smoothing (in, then back out) rounds them without shrinking the body
E_ = np.empty(len(h.data.edges) * 2, np.int64); h.data.edges.foreach_get("vertices", E_); E_ = E_.reshape(-1, 2); deg = np.bincount(E_.ravel(), minlength=len(Q))[:, None]
def around(T): return np.column_stack([np.bincount(E_[:, 0], T[E_[:, 1], i], len(T)) + np.bincount(E_[:, 1], T[E_[:, 0], i], len(T)) for i in range(T.shape[1])]) / deg
el = np.linalg.norm(Q[E_[:, 0]] - Q[E_[:, 1]], axis=1)[:, None]; mel = (np.bincount(E_[:, 0], el[:, 0], len(Q)) + np.bincount(E_[:, 1], el[:, 0], len(Q)))[:, None] / deg
M_ = smooth(0.0065, 0.0085, mel) * (1 - smooth(neck[2] - 0.02, neck[2] + 0.03, Q[:, 2:3])) * smooth(0.08, 0.13, Q[:, 2:3])      # not the face, fingers or feet
for _ in range(3): M_ = np.minimum(M_, around(M_))
for _ in range(25):
    for step in (0.5, -0.53): Q = Q + M_ * step * (around(Q) - Q)

# close the small openings at the corners of the mouth: measure the gap from the front, then ease both lips together
def lip_gap(Q):
    t_ = BVHTree.FromPolygons([Vector(v) for v in Q], [list(f.vertices) for f in h.data.polygons]); xs = np.linspace(-0.040, 0.040, 81); zs = np.arange(-0.074, -0.056, 0.0001) + HAIR_EYE[2]; g_ = np.zeros((81, 3))
    for k, x_ in enumerate(xs):
        dp = np.array([(t_.ray_cast(Vector((x_, -0.4, z_)), Vector((0, 1, 0)))[0] or Vector((0, 9, 0))).y for z_ in zs]); o = np.where(dp > dp.min() + 0.020)[0]      # looks right into the mouth: a real opening, not the lip ledge
        if len(o): g_[k] = zs[o].mean(), (len(o) + 1) * 0.0001, dp.min()
    return xs, g_
for _ in range(3):
    xs, g_ = lip_gap(Q); op = g_[:, 1] > 0; print("BUILD lip gap columns", int(op.sum()), "max %.2f mm" % (g_[:, 1].max() * 1000))
    if op.sum() < 2: break
    zm = np.interp(Q[:, 0], xs[op], g_[op, 0]); yf = np.interp(Q[:, 0], xs[op], g_[op, 2]); gap = np.interp(Q[:, 0], xs, np.convolve(np.pad(g_[:, 1], 2, "edge"), np.ones(5) / 5, "valid")); d_ = Q[:, 2] - zm
    Q[:, 2] -= np.sign(d_) * np.minimum((gap / 2 + 0.0002 * (gap > 0)) * np.exp(-(d_ / 0.0030) ** 2), np.abs(d_)) * (np.abs(Q[:, 1] - yf) < 0.012) * (np.abs(Q[:, 0]) < 0.040) * (np.abs(d_) < 0.008)
h.data.vertices.foreach_set("co", Q.ravel()); h.data.update()

# remove the invisible cornea shells, shorten the lashes, lift the inner brows a little
eo = parts["eyes"]; bm = bmesh.new(); bm.from_mesh(eo.data); ul = bm.loops.layers.uv.active
bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.link_loops and all(l[ul].uv.x > 0.86 and l[ul].uv.y < 0.13 for l in v.link_loops)], context="VERTS"); bm.to_mesh(eo.data); bm.free()
EP = coords(eo); L_ = coords(parts["eyelashes"]); BALL = {}
eu = np.zeros((len(EP), 2)); me_ = eo.data; vi_ = [l.vertex_index for l in me_.loops]; eu[vi_] = [u.uv for u in me_.uv_layers.active.data]
erad = np.minimum(np.hypot(eu[:, 0] - 0.289, eu[:, 1] - 0.292), np.hypot(eu[:, 0] - 0.706, eu[:, 1] - 0.703))
for s in (1, -1):                                          # the stock iris is dished and reflects light as a grey wedge: make the front a smooth cornea
    i = np.where(EP[:, 0] * s > 0)[0]; o = i[erad[i] > 0.16]; A = np.column_stack([2 * EP[o], np.ones(len(o))])
    f = np.linalg.lstsq(A, (EP[o] ** 2).sum(1), rcond=None)[0]; c = f[:3]; r = float(np.sqrt(f[3] + c @ c)); BALL[s] = (c, r)
    j = i[erad[i] < 0.16]; d = EP[j] - c; EP[j] = c + d / np.linalg.norm(d, axis=1, keepdims=True) * (r + 0.0005 * (1 - smooth(0.03, 0.15, erad[j])))[:, None]
    print("BUILD eyeball", s, c.round(4), round(r, 4))
eo.data.vertices.foreach_set("co", EP.ravel()); eo.data.update()
for s in (1, -1):
    c = (EP[EP[:, 0] * s > 0].min(0) + EP[EP[:, 0] * s > 0].max(0)) / 2; i = L_[:, 0] * s > 0
    v = L_[i] - c; r = np.linalg.norm(v, axis=1); r0 = np.percentile(r, 8); L_[i] = c + v * ((r0 + (r - r0) * 0.50) / r)[:, None]
parts["eyelashes"].data.vertices.foreach_set("co", L_.ravel())
B_ = coords(parts["eyebrows"])
for s in (1, -1):                                          # fuller brow: a little taller around its own centre line
    i = B_[:, 0] * s > 0; t = np.polyfit(B_[i, 0], B_[i, 2], 2); m_ = np.polyval(t, B_[i, 0]); B_[i, 2] = m_ + (B_[i, 2] - m_) * 1.35
B_[:, 2] += 0.0030 * (1 - smooth(0.010, 0.036, np.abs(B_[:, 0]))); parts["eyebrows"].data.vertices.foreach_set("co", B_.ravel())
for o in (h, *parts.values()): o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), bool))

# ---------------------------------------------------------------- 4. textures
EP = coords(eo); eye = Vector((EP.min(0) + EP.max(0)) / 2); eye_x = (BALL[1][0][0] - BALL[-1][0][0]) / 2; ez0 = HAIR_EYE[2]; knee = np.array(rig.data.bones["calf_l"].head_local)
hair, line, hair_mats, capf = hairlib.build(h, Q, Vector(HAIR_EYE), rig); parts["hair"] = hair
hb = BVHTree.FromPolygons([v.co for v in hair.data.vertices], [list(p.vertices) for p in hair.data.polygons][:capf])
near = np.array([(hb.find_nearest(Vector(v), 0.05)[3] or 0.05) if v[2] > neck[2] else 0.05 for v in Q])
R, cov = raster(h.data, np.column_stack([Q, near]))
x, y, z, nh = [R[..., i] for i in range(4)]
neckline = neck[2] - 0.090 + 0.045 * smooth(neck[1] - 0.04, neck[1] + 0.05, y) + 11.0 * x ** 2
hem = crotch[2] - 0.17
f1 = np.abs(x) - (shoulder[0] - 0.034); f2 = z - (shoulder[2] - 0.118) + 2.0 * (np.abs(x) - 0.168 + np.sqrt((np.abs(x) - 0.168) ** 2 + 0.012 ** 2))
blend = np.maximum(0.10 - np.abs(f1 - f2), 0) / 0.10; armhole = np.minimum(f1, f2) - blend ** 2 * 0.10 / 4     # rounded where the two edges meet
aa = 0.0012
suit = (1 - smooth(-aa, aa, z - neckline)) * smooth(-aa, aa, z - hem) * (1 - smooth(-aa, aa, armhole)) * cov
suit = np.where(z > neck[2] + 0.02, 0, suit)

def vnoise(freq, seed):
    """Smooth 3D noise over the body surface, roughly -1..1 (seam-free because it uses positions, not UVs)."""
    t = np.random.default_rng(seed).random(1 << 16); p = R[cov][:, :3] * freq + 100; i = np.floor(p).astype(np.int64); f = p - i; f = f * f * (3 - 2 * f); o = 0
    for c in range(8):
        d = np.array([c & 1, c >> 1 & 1, c >> 2 & 1]); g = i + d
        o = o + t[(g[:, 0] * 73856093 ^ g[:, 1] * 19349663 ^ g[:, 2] * 83492791) & 0xFFFF] * np.prod(np.where(d, f, 1 - f), 1)
    out = np.zeros((N, N)); out[cov] = (o - 0.5) * 2; return out
def spot(px, dz, sx, sz): return np.exp(-((np.abs(x) - px) / sx) ** 2 - ((z - ez0 - dz) / sz) ** 2) * (1 - smooth(eye.y + 0.012, eye.y + 0.050, y))
def lowpass(img, w, k): return blur(img * w[..., None], k) / np.maximum(blur(w, k), 1e-3)[..., None]

skin = s2l(read(os.path.join(DATA, "skins", SKIN))[..., :3])
head = smooth(neck[2] - 0.02, neck[2] + 0.06, z)
brow_ = cov & (np.abs(z - ez0 - 0.045) < 0.012) & (np.abs(x) < 0.04) & (y < eye.y); tone = np.median(skin[brow_], 0)
red = skin[..., 0] / np.maximum(skin[..., 1], 1e-3) / (tone[0] / tone[1])
mouth = smooth(0.053, 0.060, ez0 - z) * (1 - smooth(0.094, 0.102, ez0 - z)) * (1 - smooth(0.030, 0.038, np.abs(x))) * (y < eye.y + 0.01)
lipm = mouth * smooth(1.10, 1.45, blur(red, 2)); cavity = head * smooth(2.7, 3.5, red)
eyem = np.clip(1.6 * np.exp(-((np.abs(x) - eye_x) / 0.024) ** 2 - ((z - eye.z) / 0.015) ** 2), 0, 1) * (y < eye.y + 0.02)
w = cov * (1 - np.clip(lipm + cavity + eyem, 0, 1)) + 1e-4
above = line.above(x, y, z); stubble = smooth(-0.030, -0.012, above) * (z > neck[2])
low = lowpass(skin, w, 26)
limb = 1 - head                                              # body: match the face tone, keep a softened share of the photo detail
knees = np.maximum(*[np.exp(-(((x - s * knee[0]) / 0.075) ** 2 + ((z - knee[2] - 0.005) / 0.085) ** 2)) for s in (1, -1)])
ratio = np.clip(skin / np.maximum(low, 0.02), 0.5, 1.8)
outer = head * np.maximum(smooth(0.046, 0.060, np.abs(x)), smooth(eye.y + 0.035, eye.y + 0.055, y))   # sides of the face and ears: no painted streaks or patches
keep = 1 - np.maximum(np.maximum(limb * np.clip(0.30 + 0.62 * knees, 0, 0.94), 0.75 * stubble), 0.55 * outer)
even = np.maximum(np.maximum(limb, stubble), 0.85 * outer)[..., None]
body = tone * 0.96 * ratio ** keep[..., None]
cl, ct = low / low.mean(-1, keepdims=True), tone / tone.mean()  # face: calm the orange patches, leave light and dark modelling
face = skin * (ct / np.maximum(cl, 0.05)) ** ((0.75 + 0.20 * eyem) * (1 - np.clip(lipm + cavity, 0, 1)))[..., None]
face *= ((tone.mean() / np.maximum(low.mean(-1), 0.05)) ** (0.45 * (1 - np.clip(lipm + cavity + eyem, 0, 1))))[..., None]
fl = face.mean(-1) / np.maximum(low.mean(-1), 0.02); face *= (1 + eyem * (np.clip(0.86 / np.maximum(fl, 0.05), 1, 4) - 1) * 0.85)[..., None]   # remove painted eyeliner
face += 0.55 * eyem[..., None] * (face.mean(-1, keepdims=True) * ct - face)
fc = 0.55 * (1 - np.clip(lipm + cavity + eyem, 0, 1))[..., None]; face = face * (1 - fc) + face.mean(-1, keepdims=True) * ct * fc      # quieter red and yellow blotches
skin = (face * (1 - even) + body * even) * (np.array(SKIN_TONE) / tone)
with ThreadPoolExecutor(4) as ex: n1, n2, n3, nr, nf = ex.map(vnoise, (45, 150, 520, 28, 700), (1, 2, 3, 4, 5))
n3 = n3 * (0.3 + 0.7 * head)
flush = 1.1 * spot(0.046, -0.040, 0.017, 0.013) + 0.7 * spot(0.0, -0.047, 0.011, 0.010) + 0.35 * spot(0.0, -0.105, 0.014, 0.010) + 0.35 * knees * limb
skin *= (1 + 0.045 * n1 + 0.040 * n2 + 0.045 * n3)[..., None]
skin *= 1 - (np.clip(0.13 * flush + 0.035 * nr, -0.05, 0.2))[..., None] * np.array((0.15, 1.0, 0.95))
freckle = smooth(0.62, 0.80, nf) * (spot(0.030, -0.035, 0.026, 0.014) + spot(0, -0.03, 0.014, 0.014)); skin *= 1 - 0.13 * np.clip(freckle, 0, 1)[..., None] * np.array((0.7, 1, 1))
glow = np.clip(spot(0.041, -0.022, 0.015, 0.007) + 0.8 * spot(0, -0.018, 0.005, 0.020) + spot(0, -0.040, 0.006, 0.005) + 0.7 * spot(0, -0.0595, 0.006, 0.003) + 0.5 * spot(0, 0.045, 0.026, 0.014) + 0.6 * spot(0, -0.100, 0.009, 0.006) + 0.6 * spot(0.042, 0.017, 0.010, 0.004), 0, 1)
shade = 0.13 * spot(0.054, -0.050, 0.011, 0.012)             # restrained make-up: soft light on the high points, a little depth under the cheekbone
skin *= (1 + 0.05 * glow - shade)[..., None]
for c, r in BALL.values():                                 # lids: soft brown crease, dark lash line above, moist pink rim below
    d = np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) - r; fr = y < c[1]; up = smooth(-0.0015, 0.0015, z - c[2])
    crease = np.exp(-((x - c[0]) / 0.015) ** 2 - ((z - c[2] - 0.0095) / 0.0038) ** 2) * fr; skin *= 1 - 0.20 * crease[..., None] * np.array((0.75, 1, 1.05))
    line_ = (1 - smooth(0.0014, 0.0032 + 0.0010 * smooth(0, 0.012, (x - c[0]) * np.sign(c[0])), d)) * fr * up; skin = skin * (1 - 0.80 * line_[..., None]) + np.array((0.030, 0.016, 0.011)) * 0.80 * line_[..., None]
    rim_ = (1 - smooth(0.0010, 0.0030, d)) * fr * (1 - up); skin = skin * (1 - 0.55 * rim_[..., None]) + np.array((0.42, 0.185, 0.15)) * 0.55 * rim_[..., None]
lipline = np.interp(x, np.linspace(-0.04, 0.04, 161), np.random.default_rng(3).random(161) - 0.5); skin *= (1 + 0.12 * lipm * lipline)[..., None]
lip = 0.68 * lipm[..., None]; skin = skin * (1 - lip) + np.array(LIPS) * (0.6 + 0.4 * skin.mean(-1, keepdims=True) / 0.3) * lip
cavity = np.clip(blur(cavity * 1.0, 5) * 2.6, 0, 1) * head       # reach over the inner lip edge so no grey line shows
skin = skin * (1 - cavity[..., None]) + np.array((0.120, 0.034, 0.031)) * cavity[..., None]
lum = skin.mean(-1)

rng = np.random.default_rng(1)
ab = above + 0.006 * (blur(rng.random((N, N)), 2) - 0.5)
scalp = np.where((z > neck[2] + 0.02) & cov, (0.66 * smooth(0.001, 0.010, ab) + 0.26 * smooth(-0.007, 0.004, ab)) * (1 - smooth(0.009, 0.014, nh)), 0)
root = np.array(HAIR_DARK) * 0.7 + np.array(HAIR_LIGHT) * 0.3
col = skin * (1 - scalp[..., None]) + root * scalp[..., None]
col = col * (1 - suit[..., None]) + np.array(SUIT) * suit[..., None]
tzone = np.clip(spot(0, 0.045, 0.030, 0.016) + spot(0, -0.030, 0.012, 0.025), 0, 1)
rough = 0.60 - 0.07 * tzone + 0.035 * n2 + 0.05 * n3 - 0.13 * glow + 0.10 * outer; rough = rough * (1 - lipm) + 0.37 * lipm
rough = np.clip(rough, 0.36, 0.72) * (1 - suit) + 0.88 * suit; rough = rough * (1 - scalp) + 0.7 * scalp; rough = rough * (1 - cavity) + cavity
pores = blur(rng.standard_normal((N, N)), 1); pores = (pores - blur(pores, 3)) / pores.std()
detail = lum / np.maximum(blur(lum, 12), 1e-3)
hgt = ((0.008 + 0.018 * head * (1 - 0.6 * outer)) * pores * (0.75 + 0.25 * n1) + head * np.clip(detail - blur(detail, 3), -0.1, 0.1) * 0.28 * (1 - eyem) * (1 - outer)) * (1 - suit) * (1 - scalp) * (1 - cavity)
k = 1.6; nx = -k * (np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1)); ny = -k * (np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0))
nrm = np.dstack([nx, ny, np.ones_like(nx)]); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
material(h, "Skin", write("body_color", l2s(col)), write("body_orm", np.dstack([np.ones_like(rough), rough, np.zeros_like(rough)]), data=True),
         write("body_normal", nrm * 0.5 + 0.5, data=True), spec=0.42)

def tinted(sub, f, name, n, dark, light, gamma=1.0):
    t = read(os.path.join(DATA, sub, f, name), n); L = s2l(t[..., :3]).mean(-1); a = t[..., 3]
    ref = np.percentile(L[a > 0.5], 96); L = np.clip(L / ref, 0, 1) ** gamma
    return l2s(np.array(dark) + L[..., None] * (np.array(light) - np.array(dark))), a
c, a, n_ = hairlib.strand_texture(N, HAIR_DARK, HAIR_LIGHT)
hc, hn = write("hair_color", l2s(c), a), write("hair_normal", n_ * 0.5 + 0.5, data=True)
material(hair, "HairEdge", hc, normal=hn, rough=0.62, alpha="BLEND", spec=0.28); edge = hair.data.materials[0]
material(hair, "Hair", hc, normal=hn, rough=0.60, spec=0.28); hair.data.materials.append(edge)
hair.data.polygons.foreach_set("material_index", hair_mats)
c, a = tinted("eyebrows", BROW, BROW + ".png", 512, (0.013, 0.0080, 0.0060), (0.040, 0.025, 0.018))
bx = np.abs(raster(parts["eyebrows"].data, coords(parts["eyebrows"])[:, :1])[0][::4, ::4, 0]); b0 = np.abs(coords(parts["eyebrows"])[:, 0]).min()
a = a * (0.25 + 0.75 * smooth(b0 + 0.001, b0 + 0.013, bx))          # inner ends fade in
material(parts["eyebrows"], "Eyebrows", write("brow_color", c, np.clip((a - 0.05) * 1.5, 0, 1) * 0.88), rough=0.7, alpha="BLEND", spec=0.2)
t = read(os.path.join(DATA, "eyelashes", LASH, LASH + ".png"), 512)
lash = t[..., 3] ** 0.8 * np.where((np.arange(512) / 512 > 0.47)[:, None], 0.95, 0.45)        # lower lashes much lighter
material(parts["eyelashes"], "Eyelashes", write("lash_color", np.ones((512, 512, 3)) * l2s(np.array((0.012, 0.008, 0.006))), lash), rough=0.8, alpha="BLEND", spec=0.1)
# eyes: natural brown iris, softer whites, shade under the upper lid
e = s2l(read(os.path.join(DATA, "eyes", "materials", EYE + "_eye.png"), N)[..., :3]); rs = raster(eo.data, EP)[0]; ez_ = rs[..., 2]; sd = np.where(rs[..., 0] > 0, 1, -1)
cx, cz = (np.where(sd > 0, BALL[1][0][i], BALL[-1][0][i]) for i in (0, 2)); dx, dz = rs[..., 0] - cx, ez_ - cz
v_, u_ = np.mgrid[0:N, 0:N] / N; rad = np.minimum(np.hypot(u_ - 0.289, v_ - 0.292), np.hypot(u_ - 0.706, v_ - 0.703))
iris = 1 - smooth(0.108, 0.120, rad); pupil = 1 - smooth(0.036, 0.042, rad); il = e.mean(-1); il = np.clip(il / np.percentile(il[(rad > 0.05) & (rad < 0.10)], 95), 0, 1.3)[..., None]
ic = np.array((0.020, 0.010, 0.0055)) + il * np.array((0.068, 0.034, 0.0165)) * (1 + 0.5 * smooth(0.002, -0.004, dz))[..., None]; ic = ic * (1 - 0.65 * smooth(0.088, 0.112, rad))[..., None] * (1 - 0.97 * pupil)[..., None]
white = e * np.array((0.80, 0.755, 0.725)) * (1 - 0.35 * smooth(0.13, 0.25, rad))[..., None]
white = white * (1 - smooth(0.0075, 0.0125, -dx * sd)[..., None] * np.array((0.12, 0.42, 0.42)))      # pink towards the inner corner
e = (white * (1 - iris[..., None]) + ic * iris[..., None]) * (1 - 0.55 * smooth(eye.z + 0.001, eye.z + 0.0085, ez_))[..., None]
catch = 0.85 * (1 - smooth(0.0003, 0.0010, np.hypot((dx + 0.0017) * 1.15, dz - 0.0023)))
e = e + np.clip(catch, 0, 1)[..., None] * (0.85 - e)        # small painted catchlight, same side in both eyes; survives the GLB export
material(eo, "Eyes", write("eye_color", l2s(e.reshape(N // 2, 2, N // 2, 2, 3).mean((1, 3)))), rough=0.10, spec=0.12)
for n_, o in (("Hair", parts["hair"]), ("Eyebrows", parts["eyebrows"]), ("Eyelashes", parts["eyelashes"]), ("Eyes", parts["eyes"]), ("Armature", rig)): o.name = n_
studio.setup(); studio.viewports()
bpy.data.orphans_purge(do_recursive=True)
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "avatar.blend"), compress=True)
tris = {o.name: sum(len(p.vertices) - 2 for p in o.data.polygons) for o in bpy.data.collections["AVATAR"].all_objects if o.type == "MESH"}
print("BUILD tris", tris, sum(tris.values()), "| bones", len(bones), "| neck", neck.round(3), "crotch", crotch.round(3), "shoulder", shoulder.round(3))
