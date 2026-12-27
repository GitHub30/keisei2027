"""共通部品: numpyベースのメッシュ生成器、材質、レンダ設定。単位は m、レール頭頂 z=0、x=進行方向、y=左、z=上。"""
import bpy, math, os, sys, json
import numpy as np
from mathutils import Matrix, Vector, Euler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
ASSETS = os.environ.get("KEISEI_ASSETS", "/tmp/claude-0/s/566420577236/scratchpad/assets")
RNG = np.random.default_rng(7)


# ---------------------------------------------------------------- メッシュ生成
def rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                     "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis], float)


class MB:
    """複数の部品・材質を1メッシュにまとめるビルダー。"""

    def __init__(self):
        self.V = []; self.F = []; self.A = []; self.n = 0; self.mats = []

    def _mi(self, m):
        if m not in self.mats: self.mats.append(m)
        return self.mats.index(m)

    def add(self, V, F, mat, R=None, t=None, A=None):
        V = np.asarray(V, float)
        if R is not None: V = V @ np.asarray(R).T
        if t is not None: V = V + np.asarray(t, float)
        mi = self._mi(mat)
        if isinstance(F, np.ndarray): F = [F]
        else:
            g = {}
            for f in F: g.setdefault(len(f), []).append(f)
            F = [np.array(v) for v in g.values()]
        for f in F: self.F.append((f + self.n, mi))
        self.V.append(V); self.A.append(np.zeros(len(V)) if A is None else np.asarray(A, float)); self.n += len(V)
        return self

    # --- 面取り付き直方体
    def box(self, size, loc, mat, c=0.004, R=None):
        h = np.array(size, float) / 2; c = min(c, h.min() * 0.45)
        V = []; idx = {}
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    for k in range(3):
                        p = np.array([sx, sy, sz]) * h
                        for j in range(3):
                            if j != k: p[j] -= [sx, sy, sz][j] * c
                        idx[(sx, sy, sz, k)] = len(V); V.append(p)
        F = []
        for k in range(3):
            a, b = [(1, 2), (2, 0), (0, 1)][k]
            for s in (-1, 1):
                q = []
                for (u, v) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    t = [0, 0, 0]; t[k] = s; t[a] = u; t[b] = v; q.append(idx[(*t, k)])
                F.append(tuple(q if s > 0 else q[::-1]))
        for k in range(3):                       # 稜線の面取り
            a, b = [(1, 2), (2, 0), (0, 1)][k]
            for sa in (-1, 1):
                for sb in (-1, 1):
                    t0 = [0, 0, 0]; t0[a] = sa; t0[b] = sb; t1 = list(t0); t0[k] = -1; t1[k] = 1
                    q = [idx[(*t0, a)], idx[(*t1, a)], idx[(*t1, b)], idx[(*t0, b)]]
                    F.append(tuple(q if sa * sb < 0 else q[::-1]))
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    q = [idx[(sx, sy, sz, k)] for k in range(3)]
                    F.append(tuple(q if sx * sy * sz > 0 else q[::-1]))
        return self.add(V, F, mat, R, loc)

    # --- 回転体: prof=[(r, a)...] を axis まわりに回す
    def lathe(self, prof, mat, n=96, axis="y", loc=(0, 0, 0), closed=False, R=None, a0=0.0, a1=2 * math.pi):
        prof = np.asarray(prof, float); m = len(prof)
        full = abs(a1 - a0 - 2 * math.pi) < 1e-6
        th = np.linspace(a0, a1, n, endpoint=not full)
        r = prof[:, 0][None]; a = np.broadcast_to(prof[:, 1][None], (n, m))
        c, s = np.cos(th)[:, None], np.sin(th)[:, None]
        if axis == "y": V = np.stack([r * s, a, r * c], -1)
        elif axis == "x": V = np.stack([a, r * c, r * s], -1)
        else: V = np.stack([r * c, r * s, a], -1)
        V = V.reshape(-1, 3)
        i = np.arange(n if full else n - 1); j = np.arange(m if closed else m - 1)
        I, J = np.meshgrid(i, j, indexing="ij"); I2 = (I + 1) % n; J2 = (J + 1) % m
        F = np.stack([I * m + J, I2 * m + J, I2 * m + J2, I * m + J2], -1).reshape(-1, 4)
        arc = np.r_[0, np.cumsum(np.hypot(*np.diff(prof, axis=0).T))]
        return self.add(V, F, mat, R, loc, np.tile(arc, n))

    def cyl(self, r, h, loc, mat, axis="z", n=32, c=0.002, R=None, r2=None):
        r2 = r if r2 is None else r2; c = min(c, h * .3, r * .4)
        p = [(0, -h / 2), (r - c, -h / 2), (r, -h / 2 + c), (r2, h / 2 - c), (r2 - c, h / 2), (0, h / 2)]
        return self.lathe(p, mat, n, axis, loc, R=R)

    def ring(self, r0, r1, h, loc, mat, axis="z", n=48, c=0.003, R=None):
        p = [(r0 + c, -h / 2), (r1 - c, -h / 2), (r1, -h / 2 + c), (r1, h / 2 - c), (r1 - c, h / 2), (r0 + c, h / 2), (r0, h / 2 - c), (r0, -h / 2 + c)]
        return self.lathe(p, mat, n, axis, loc, closed=True, R=R)

    # --- 断面 prof(N,2) を frames=[(origin, U, W)] に沿って掃引 (点 = o + U*p0 + W*p1)
    def sweep(self, prof, frames, mat, closed=True, cap=True, loop=False):
        m = len(frames)
        profs = prof if isinstance(prof, list) else [prof] * m
        k = len(profs[0]); V = np.concatenate([np.asarray(o)[None] + np.outer(p[:, 0], U) + np.outer(p[:, 1], W) for (o, U, W), p in zip(frames, profs)])
        I, J = np.meshgrid(np.arange(m if loop else m - 1), np.arange(k if closed else k - 1), indexing="ij")
        I2 = (I + 1) % m; J2 = (J + 1) % k
        F = [np.stack([I * k + J, I2 * k + J, I2 * k + J2, I * k + J2], -1).reshape(-1, 4)]
        if cap and closed and not loop:
            F += [np.arange(k)[None, ::-1].copy(), (np.arange(k) + (m - 1) * k)[None].copy()]
        mi = self._mi(mat)
        for f in F: self.F.append((f + self.n, mi))
        self.V.append(V); self.A.append(np.zeros(len(V))); self.n += len(V)
        return self

    def tube(self, pts, r, mat, n=10, loop=False):
        P = np.asarray(pts, float); m = len(P)
        T = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) if loop else np.gradient(P, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
        u = np.cross(T[0], [0, 0, 1.0]); u = u if np.linalg.norm(u) > 1e-3 else np.cross(T[0], [0, 1.0, 0]); u /= np.linalg.norm(u)
        th = np.linspace(0, 2 * np.pi, n, endpoint=False); prof = np.c_[np.cos(th), np.sin(th)] * r; fr = []
        for i in range(m):
            u = u - T[i] * (u @ T[i]); u /= np.linalg.norm(u); fr.append((P[i], u, np.cross(T[i], u)))
        return self.sweep(prof, fr, mat, loop=loop)

    # --- 多角形の押し出し (穴なし)。plane: 'xz','xy','yz'、押し出し方向は残りの軸
    def prism(self, poly, h, mat, plane="xz", loc=(0, 0, 0), c=0.004, R=None):
        P = np.asarray(poly, float); k = len(P)
        area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
        if area < 0: P = P[::-1]
        d1 = P - np.roll(P, 1, 0); d2 = np.roll(P, -1, 0) - P
        n1 = np.c_[-d1[:, 1], d1[:, 0]]; n2 = np.c_[-d2[:, 1], d2[:, 0]]
        n1 /= np.linalg.norm(n1, axis=1)[:, None] + 1e-12; n2 /= np.linalg.norm(n2, axis=1)[:, None] + 1e-12
        b = n1 + n2; b /= np.maximum((b * n1).sum(1)[:, None], .35)      # 内側へのマイター
        I = P + b * c; c = min(c, h * .4)
        rings = [(I, -h / 2), (P, -h / 2 + c), (P, h / 2 - c), (I, h / 2)]
        V = np.concatenate([np.c_[p, np.full(k, a)] for p, a in rings])
        F = [np.array([[r * k + i, r * k + (i + 1) % k, (r + 1) * k + (i + 1) % k, (r + 1) * k + i] for r in range(3) for i in range(k)]),
             np.arange(k)[None, ::-1].copy(), (np.arange(k) + 3 * k)[None].copy()]
        perm = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (2, 0, 1)}[plane]
        V = V[:, perm] if plane != "xz" else np.c_[V[:, 0], V[:, 2], V[:, 1]]
        if R is not None: V = V @ np.asarray(R).T
        V = V + np.asarray(loc); mi = self._mi(mat)
        for f in F: self.F.append((f + self.n, mi))
        self.V.append(V); self.A.append(np.zeros(len(V))); self.n += len(V)
        return self

    def bolt(self, loc, r, h, mat, axis="z", R=None, washer=True):
        a = np.arange(6) * np.pi / 3
        pl = {"z": "xy", "y": "xz", "x": "yz"}[axis]
        if washer: self.cyl(r * 1.55, h * .28, loc, mat, axis, 20, .0008, R)
        off = {"z": (0, 0, h * .55), "y": (0, h * .55, 0), "x": (h * .55, 0, 0)}[axis]
        return self.prism(np.c_[np.cos(a), np.sin(a)] * r, h, mat, pl, np.asarray(loc) + off, r * .12, R)

    def obj(self, name, smooth=32.0, coll=None, fix=True):
        V = np.concatenate(self.V); me = bpy.data.meshes.new(name)
        nl = sum(f.size for f, _ in self.F); nf = sum(len(f) for f, _ in self.F)
        me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me.loops.add(nl); me.polygons.add(nf)
        me.loops.foreach_set("vertex_index", np.concatenate([f.ravel() for f, _ in self.F]).astype(np.int32))
        tot = np.concatenate([np.full(len(f), f.shape[1]) for f, _ in self.F]); st = np.r_[0, np.cumsum(tot)[:-1]]
        me.polygons.foreach_set("loop_start", st.astype(np.int32))
        me.polygons.foreach_set("material_index", np.concatenate([np.full(len(f), m) for f, m in self.F]).astype(np.int32))
        for m in self.mats: me.materials.append(m)
        me.attributes.new("arc", "FLOAT", "POINT").data.foreach_set("value", np.concatenate(self.A).astype(np.float32))
        me.update(calc_edges=True); me.validate()
        if fix:
            import bmesh
            bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
        if smooth:
            me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(smooth))
        o = bpy.data.objects.new(name, me); (coll or bpy.context.scene.collection).objects.link(o)
        return o


def rrect(w, h, r, n=6, cx=0.0, cy=0.0):
    """角丸長方形 (反時計回り)。"""
    P = []
    for (sx, sy, a) in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for t in np.radians(np.linspace(a, a + 90, n)):
            P.append((cx + sx * (w / 2 - r) + r * math.cos(t), cy + sy * (h / 2 - r) + r * math.sin(t)))
    return np.array(P)


def catmull(P, n=8):
    P = np.asarray(P, float); Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    for i in range(1, len(Q) - 2):
        for t in np.linspace(0, 1, n, endpoint=False):
            a, b, c, d = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
            out.append(.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t ** 3))
    out.append(P[-1]); return np.array(out)


# ---------------------------------------------------------------- 材質
_img = {}


def img(tex, kind, noncolor=False):
    p = os.path.join(ASSETS, tex, kind + ".jpg")
    if (p, noncolor) not in _img:
        im = bpy.data.images.load(p, check_existing=False)
        if noncolor: im.colorspace_settings.name = "Non-Color"
        _img[(p, noncolor)] = im
    return _img[(p, noncolor)]


class NT:
    """ノードツリーの短縮記法。"""

    def __init__(self, name):
        self.mat = bpy.data.materials.new(name); self.mat.use_nodes = True
        self.t = self.mat.node_tree; self.b = self.t.nodes["Principled BSDF"]; self.out = self.t.nodes["Material Output"]

    def n(self, typ, **kw):
        nd = self.t.nodes.new(typ)
        for k, v in kw.items():
            if k.startswith("i_"): nd.inputs[k[2:]].default_value = v
            else: setattr(nd, k, v)
        return nd

    def l(self, a, b): self.t.links.new(a, b); return b

    def math(self, op, a, b=0.5, clamp=False):
        nd = self.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b)):
            if hasattr(v, "is_output") or isinstance(v, bpy.types.NodeSocket): self.l(v, nd.inputs[i])
            else: nd.inputs[i].default_value = v
        return nd.outputs[0]

    def mix(self, f, a, b, mode="MIX"):
        nd = self.n("ShaderNodeMix", data_type="RGBA", blend_type=mode, clamp_factor=True)
        for sock, v in ((nd.inputs[0], f), (nd.inputs[6], a), (nd.inputs[7], b)):
            if isinstance(v, bpy.types.NodeSocket): self.l(v, sock)
            elif sock.type == "RGBA": sock.default_value = (v, v, v, 1) if np.isscalar(v) else (*v, 1) if len(v) == 3 else v
            else: sock.default_value = v
        return nd.outputs[2]

    def ramp(self, f, a, b, lo=0.0, hi=1.0):
        nd = self.n("ShaderNodeMapRange", i_Value=0.0, clamp=True, interpolation_type="SMOOTHSTEP")
        self.l(f, nd.inputs[0]); nd.inputs[1].default_value = a; nd.inputs[2].default_value = b
        nd.inputs[3].default_value = lo; nd.inputs[4].default_value = hi
        return nd.outputs[0]

    def noise(self, vec, scale, detail=3.0, rough=0.55, stretch=None):
        if stretch:
            mp = self.n("ShaderNodeMapping"); mp.inputs["Scale"].default_value = stretch; self.l(vec, mp.inputs[0]); vec = mp.outputs[0]
        nd = self.n("ShaderNodeTexNoise", i_Scale=scale, i_Detail=detail, i_Roughness=rough); self.l(vec, nd.inputs["Vector"])
        return nd.outputs[0]

    def coord(self, kind="Object"): return self.n("ShaderNodeTexCoord").outputs[kind]

    def attr(self, name): return self.n("ShaderNodeAttribute", attribute_name=name).outputs["Fac"]

    def geo(self, kind="Position"): return self.n("ShaderNodeNewGeometry").outputs[kind]

    def sep(self, v):
        nd = self.n("ShaderNodeSeparateXYZ"); self.l(v, nd.inputs[0]); return nd.outputs

    def tex(self, vec, tex, kind, scale, noncolor=False, blend=0.25):
        mp = self.n("ShaderNodeMapping"); mp.inputs["Scale"].default_value = (scale,) * 3 if np.isscalar(scale) else scale; self.l(vec, mp.inputs[0])
        nd = self.n("ShaderNodeTexImage", image=img(tex, kind, noncolor), projection="BOX", projection_blend=blend)
        self.l(mp.outputs[0], nd.inputs[0]); return nd.outputs[0]

    def bump(self, h, strength=0.3, dist=0.002, normal=None):
        nd = self.n("ShaderNodeBump", i_Strength=strength, i_Distance=dist); self.l(h, nd.inputs["Height"])
        if normal is not None: self.l(normal, nd.inputs["Normal"])
        return nd.outputs[0]

    def set(self, **kw):
        for k, v in kw.items():
            s = self.b.inputs[k.replace("_", " ")]
            if isinstance(v, bpy.types.NodeSocket): self.l(v, s)
            else: s.default_value = (*v, 1) if isinstance(v, (tuple, list)) and len(v) == 3 else v
        return self


def flat(name, col, rough=.5, metal=0., **kw):
    return NT(name).set(Base_Color=col, Roughness=rough, Metallic=metal, **kw).mat


def emis(name, col, strength):
    return NT(name).set(Base_Color=(0, 0, 0), Emission_Color=col, Emission_Strength=strength).mat


def textured(name, tex, scale, tint=(1, 1, 1), tint_f=0.0, bright=1.0, rough=(0.0, 1.0), metal=0.0, bump=0.4, dist=0.004, dirt=None, coord="Object", spec=.5):
    """BOX投影の画像テクスチャ + 任意の汚れ (dirt=(色, 量, ノイズ周波数))。"""
    m = NT(name); v = m.coord(coord); c = m.tex(v, tex, "Diffuse", scale)
    c = m.mix(1.0, c, (bright,) * 3, "MULTIPLY")
    if tint_f: c = m.mix(tint_f, c, tint, "MULTIPLY")
    r = m.tex(v, tex, "Rough", scale, True); r = m.ramp(r, 0, 1, *rough)
    if dirt:
        f = m.ramp(m.noise(v, dirt[2], 4), 0.62 - dirt[1] * .5, 0.75 - dirt[1] * .3); c = m.mix(f, c, dirt[0]); r = m.mix(f, r, .85)
    m.set(Base_Color=c, Roughness=r, Metallic=metal, Specular_IOR_Level=spec)
    if bump: m.set(Normal=m.bump(m.tex(v, tex, "Displacement", scale, True), bump, dist))
    return m.mat


# ---------------------------------------------------------------- レンダ設定
def setup(w=1080, h=1920, spp=12, fps=30, motion=True, world=(0.004, 0.005, 0.006), look="AgX - Medium High Contrast", exposure=0.0, bounces=4, seed=0):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _img.clear()
    sc = bpy.context.scene; r = sc.render; cy = sc.cycles
    r.engine = "CYCLES"; cy.device = "CPU"; r.resolution_x = w; r.resolution_y = h; r.resolution_percentage = 100; r.fps = fps
    cy.samples = spp; cy.use_adaptive_sampling = True; cy.adaptive_threshold = 0.03; cy.adaptive_min_samples = max(4, spp // 3)
    cy.use_denoising = True; cy.denoiser = "OPENIMAGEDENOISE"; cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"; cy.denoising_prefilter = "ACCURATE" if spp > 40 else "FAST"
    cy.max_bounces = bounces; cy.diffuse_bounces = min(2, bounces); cy.glossy_bounces = min(3, bounces); cy.transmission_bounces = 3; cy.transparent_max_bounces = 8
    cy.caustics_reflective = False; cy.caustics_refractive = False; cy.sample_clamp_indirect = 4.0; cy.sample_clamp_direct = 0.0; cy.blur_glossy = 0.6
    cy.use_light_tree = False; cy.debug_bvh_type = "STATIC_BVH"; r.use_persistent_data = True; cy.seed = seed      # 光源が少ないのでライトツリー無しの方が約25%速い
    r.use_motion_blur = motion; r.motion_blur_shutter = 0.5
    sc.view_settings.view_transform = "AgX"
    try: sc.view_settings.look = look
    except TypeError: pass
    sc.view_settings.exposure = exposure
    wd = bpy.data.worlds.new("W"); sc.world = wd; wd.use_nodes = True
    wd.node_tree.nodes["Background"].inputs[0].default_value = (*world, 1)
    r.image_settings.file_format = "PNG"; r.image_settings.color_mode = "RGB"; r.image_settings.compression = 15
    return sc


def hdri(path, strength=1.0, rotz=0.0, cam_col=None, sat=1.0):
    w = bpy.context.scene.world; t = w.node_tree; bg = t.nodes["Background"]
    e = t.nodes.new("ShaderNodeTexEnvironment"); e.image = bpy.data.images.load(path if os.path.isabs(path) else os.path.join(ASSETS, path))
    m = t.nodes.new("ShaderNodeMapping"); m.inputs["Rotation"].default_value[2] = rotz; c = t.nodes.new("ShaderNodeTexCoord")
    t.links.new(c.outputs["Generated"], m.inputs[0]); t.links.new(m.outputs[0], e.inputs[0]); hs = t.nodes.new("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = sat; t.links.new(e.outputs[0], hs.inputs["Color"]); t.links.new(hs.outputs[0], bg.inputs[0]); bg.inputs[1].default_value = strength
    if cam_col is not None:                      # カメラからは単色に見せる
        lp = t.nodes.new("ShaderNodeLightPath"); b2 = t.nodes.new("ShaderNodeBackground"); b2.inputs[0].default_value = (*cam_col, 1); mx = t.nodes.new("ShaderNodeMixShader")
        t.links.new(lp.outputs["Is Camera Ray"], mx.inputs[0]); t.links.new(bg.outputs[0], mx.inputs[1]); t.links.new(b2.outputs[0], mx.inputs[2])
        t.links.new(mx.outputs[0], t.nodes["World Output"].inputs[0])
    return e


def area(loc, target, size, power, col=(1, 1, 1), size_y=None, spread=180, name="A", vis=False):
    l = bpy.data.lights.new(name, "AREA"); l.energy = power; l.color = col; l.size = size; l.spread = math.radians(spread)
    if size_y: l.shape = "RECTANGLE"; l.size_y = size_y
    o = bpy.data.objects.new(name, l); o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); bpy.context.scene.collection.objects.link(o)
    o.visible_camera = vis
    return o


def camera(loc, target, lens=35, fstop=None, focus=None, roll=0.0, sensor=36.0):
    c = bpy.data.cameras.new("cam"); o = bpy.data.objects.new("cam", c); bpy.context.scene.collection.objects.link(o); bpy.context.scene.camera = o
    c.sensor_fit = "VERTICAL"; c.sensor_height = sensor; c.lens = lens; c.clip_start = .01; c.clip_end = 5000
    aim(o, loc, target, roll)
    if fstop: c.dof.use_dof = True; c.dof.aperture_fstop = fstop; c.dof.focus_distance = focus or (Vector(target) - Vector(loc)).length
    return o


def aim(o, loc, target, roll=0.0):
    o.location = loc; q = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y"); o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = q @ Euler((0, 0, roll)).to_quaternion()


def key(o, f, loc=None, quat=None, scale=None):
    if loc is not None: o.location = loc; o.keyframe_insert("location", frame=f)
    if quat is not None: o.rotation_mode = "QUATERNION"; o.rotation_quaternion = quat; o.keyframe_insert("rotation_quaternion", frame=f)
    if scale is not None: o.scale = scale; o.keyframe_insert("scale", frame=f)


def linearize(objs=None):
    for a in bpy.data.actions:
        try: curves = a.fcurves
        except AttributeError:
            curves = [fc for ly in a.layers for st in ly.strips for bag in st.channelbags for fc in bag.fcurves]
        for fc in curves:
            for k in fc.keyframe_points: k.interpolation = "LINEAR"


def empty(name, loc=(0, 0, 0), parent=None):
    o = bpy.data.objects.new(name, None); o.location = loc; bpy.context.scene.collection.objects.link(o); o.parent = parent; o.empty_display_size = .1
    return o


def inst(src, name, loc=(0, 0, 0), parent=None, rotz=0.0, scale=(1, 1, 1)):
    o = bpy.data.objects.new(name, src.data); o.location = loc; o.rotation_euler = (0, 0, rotz); o.scale = scale; o.parent = parent
    bpy.context.scene.collection.objects.link(o); return o


def render(path, frame=None):
    sc = bpy.context.scene
    if frame is not None: sc.frame_set(frame)
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)


def project(pts):
    """3D点→画面座標(px) [(x,y,深度)]。ラベル合成用。"""
    from bpy_extras.object_utils import world_to_camera_view as w2c
    sc = bpy.context.scene; r = sc.render; bpy.context.view_layer.update(); out = []
    for p in pts:
        c = w2c(sc, sc.camera, Vector(p)); out.append((c.x * r.resolution_x, (1 - c.y) * r.resolution_y, c.z))
    return out
