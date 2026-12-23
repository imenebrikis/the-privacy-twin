"""Sleek pulled-back hair with a low bun: strand-aligned quads, one tiling texture, glTF-safe."""
import bpy, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

# Hairline height above the eyes (m) by angle from the face centre (0 = forehead, 180 = nape).
LINE = np.array([(0, .0735), (12, .0745), (27, .0735), (42, .062), (56, .043), (66, .026), (74, .010), (82, .008), (95, .011), (108, .003), (122, -.026), (138, -.058), (180, -.072)])

def smooth(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

class Hairline:
    def __init__(self, P, eye):
        self.ez = eye.z; f = P[(np.abs(P[:, 2] - eye.z - .05) < .015)]
        self.c = Vector((0, (f[:, 1].min() + f[:, 1].max()) / 2, eye.z - .005))   # low centre: strands sweep past the crown to the forehead
        a = np.arange(0, 181); l = np.interp(a, LINE[:, 0], LINE[:, 1])
        k = np.ones(13) / 13; self.l = np.convolve(np.pad(l, 6, "reflect"), k, "valid"); self.a = a
    def above(self, x, y, z):
        """Positive inside the hair, in metres."""
        return z - self.ez - np.interp(np.degrees(np.arctan2(np.abs(x), -(y - self.c.y))), self.a, self.l)

def noise1(n, cells, rng):
    """Periodic smooth 1D noise in 0..1."""
    v = rng.random(cells); x = np.arange(n) * cells / n; i = x.astype(int); f = x - i; f = f * f * (3 - 2 * f)
    return v[i % cells] * (1 - f) + v[(i + 1) % cells] * f

def strand_texture(n, dark, light):
    """Linear colour, alpha and tangent normal. Strands run along v; v=1 is the hairline."""
    rng = np.random.default_rng(7); v = (np.arange(n) + .5) / n
    L = np.zeros((n, n))
    for cells, amp, warp in ((24, .22, 3), (90, .25, 2), (300, .28, 1.5), (800, .25, 1)):
        base = noise1(n, cells, rng); sh = (noise1(n, 5, rng) - .5) * n / cells * warp
        idx = (np.arange(n)[None, :] + sh[:, None]).astype(int) % n; L += amp * base[idx]
    L *= .85 + .3 * noise1(n, 7, rng)[:, None]
    L = np.clip((L - .28) / .5, 0, 1)
    col = np.array(dark) + (L ** 1.6)[..., None] * (np.array(light) - np.array(dark))
    s = .45 * noise1(n, 1024, rng) + .35 * noise1(n, 640, rng) + .20 * noise1(n, 61, rng); s = np.argsort(np.argsort(s)) / n
    f = (v - .955) / .038                                 # density thins strand by strand over the last 14 mm
    alpha = smooth(-.30, .30, s[None, :] - 1.6 * f[:, None] + .30) * (1 - .75 * smooth(.25, 1, f))[:, None]
    nx = -.55 * (np.roll(L, -1, 1) - np.roll(L, 1, 1)); nrm = np.dstack([nx, np.zeros_like(nx), np.ones_like(nx)])
    return col, alpha, nrm / np.linalg.norm(nrm, axis=-1, keepdims=True)

def build(body, P, eye, rig, nt=132, nr=40):
    hl = Hairline(P, eye); C = hl.c
    tree = BVHTree.FromPolygons([Vector(v) for v in P], [list(p.vertices) for p in body.data.polygons])
    d0 = Vector((0, 1, -.10)).normalized(); e1 = Vector((1, 0, 0)); e2 = d0.cross(e1)
    D = lambda ph, th: math.cos(ph) * d0 + math.sin(ph) * (math.cos(th) * e1 + math.sin(th) * e2)
    def hit(d): r = tree.ray_cast(C + d * .25, -d, .25); return (.25 - r[3]) if r[0] else .09
    th = np.arange(nt) * 2 * math.pi / nt; phs = np.linspace(.05, 3.05, 150)
    R = np.array([[hit(D(p, t)) for p in phs] for t in th])
    for _ in range(40):                                  # shave ears off the skull radius field
        B = (np.roll(R, 1, 0) + np.roll(R, -1, 0) + np.roll(R, 2, 0) + np.roll(R, -2, 0) + np.roll(R, 1, 1) + np.roll(R, -1, 1)) / 6
        B[:, 0], B[:, -1] = R[:, 0], R[:, -1]; R = np.minimum(R, B + .0004)
    pm = np.zeros(nt)
    for i, t in enumerate(th):
        for j, p in enumerate(phs):
            q = C + D(p, t) * R[i, j]
            if hl.above(q.x, q.y, q.z) < 0: break
        else: raise RuntimeError("strand %d never reaches the hairline" % i)
        pm[i] = phs[j]
    for _ in range(3): pm = (np.roll(pm, 1) + 2 * pm + np.roll(pm, -1)) / 4
    pm = pm + .045 + .022 * (noise1(nt, 17, np.random.default_rng(5)) - .5)      # wisps reach past an uneven hairline
    rng = np.random.default_rng(3); comb = noise1(nt, 33, rng) * .6 + noise1(nt, 11, rng) * .4 - .5
    verts, uvs, faces, mats = [], [], [], []
    EDGE, TILE = .020, .36                               # soft hairline band and texture length, in metres
    for i in range(nt + 1):
        k = i % nt
        span = pm[k] - .10; e = min(EDGE / .1 / span, .4)
        for t in np.concatenate([np.linspace(0, 1 - e, nr - 5), np.linspace(1 - e, 1, 6)[1:]]):
            ph = .10 + span * t; r = np.interp(ph, phs, R[k])
            th_ = .0014 + .0095 * (1 - smooth(.45, 1.0, t)) + .0012 * comb[k] * (1 - smooth(.75, 1, t))
            verts.append(C + D(ph, th[k]) * (r + th_)); uvs.append((i / nt, .997 - (1 - t) * span * .1 / TILE))
    for i in range(nt):
        for j in range(nr - 1):
            a = i * nr + j; faces.append((a, a + 1, a + nr + 1, a + nr)); mats.append(1 if j >= nr - 6 else 0)
    # bun: a tapered coil over a flattened core
    base = C + d0 * (np.mean(R[:, 0]) + .008); ns, nk = 110, 16; o = len(verts); ctr = []
    for s in np.linspace(0, 1, ns):
        a = 2 * math.pi * 2.35 * s + 1.2; rr = .034 * (1 - s) ** .85
        ctr.append(base + (math.cos(a) * e1 + math.sin(a) * e2) * rr + d0 * (.006 + .026 * s ** 1.1))
    for i, s in enumerate(np.linspace(0, 1, ns)):
        T = (ctr[min(i + 1, ns - 1)] - ctr[max(i - 1, 0)]).normalized(); N_ = (d0 - T * d0.dot(T)).normalized(); Bn = T.cross(N_)
        w = .0185 * (1 - .42 * s) * smooth(-.02, .05, s) * (1 - .75 * smooth(.93, 1, s))
        for k in range(nk + 1):
            a = 2 * math.pi * k / nk; g = 1 + .05 * math.sin(5 * a + 9 * s)
            verts.append(ctr[i] + (math.cos(a) * N_ + math.sin(a) * Bn) * w * g); uvs.append((.34 * k / nk + .5 * s, .05 + (s * 2.6) % 1 * 0 + .7 * s))
    for i in range(ns - 1):
        for k in range(nk): a = o + i * (nk + 1) + k; faces.append((a, a + 1, a + nk + 2, a + nk + 1)); mats.append(0)
    o = len(verts); m1, m2 = 10, 24
    for i in range(m1 + 1):
        for k in range(m2 + 1):
            p, a = math.pi / 2 * i / m1, 2 * math.pi * k / m2
            verts.append(base - d0 * .008 + (math.cos(a) * e1 + math.sin(a) * e2) * .043 * math.sin(p) + d0 * .034 * math.cos(p)); uvs.append((k / m2, .1 + .6 * i / m1))
    for i in range(m1):
        for k in range(m2): a = o + i * (m2 + 1) + k; faces.append((a, a + m2 + 1, a + m2 + 2, a + 1)); mats.append(0)
    me = bpy.data.meshes.new("Hair"); me.from_pydata([tuple(v) for v in verts], [], faces); uv = me.uv_layers.new(name="UVMap")
    for l in me.loops: uv.data[l.index].uv = uvs[l.vertex_index]
    ob = bpy.data.objects.new("Hair", me); bpy.context.scene.collection.objects.link(ob)
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool)); me["edge"] = 0
    # consistent outward normals per shell
    me.update(); cen = np.array(C)
    capf = nt * (nr - 1); flip = [p.index for p in me.polygons if p.index < capf and Vector(p.normal).dot(p.center - C) < 0]
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    for f in flip: bm.faces[f].normal_flip()
    tube = [bm.faces[i] for i in range(capf, capf + (ns - 1) * nk)]
    f = tube[len(tube) // 3]; seg = (f.index - capf) // nk; f.normal_update()
    if f.normal.dot(f.calc_center_median() - ctr[seg]) < 0:
        for q in tube: q.normal_flip()
    core = [bm.faces[i] for i in range(capf + (ns - 1) * nk, len(bm.faces))]
    f = core[len(core) // 2]; f.normal_update()
    if f.normal.dot(f.calc_center_median() - base) < 0:
        for q in core: q.normal_flip()
    bm.to_mesh(me); bm.free()
    vg = ob.vertex_groups.new(name="head"); vg.add(range(len(me.vertices)), 1.0, "REPLACE")
    ob.parent = rig; mod = ob.modifiers.new("Armature", "ARMATURE"); mod.object = rig
    return ob, hl, np.array(mats, np.int32), capf
