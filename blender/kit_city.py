"""空撮シーン: 国土地理院の空中写真 + PLATEAU建物 + OSM線形。原点 (35.7135N, 139.8165E)、x=東, y=北, z=地面0。"""
from kit_core import *
import glob

CD = os.environ.get("KEISEI_GEO", "/tmp/claude-0/s/566420577236/scratchpad"); Z0 = 35.5
_d = json.load(open(f"{CD}/osm/down.json")); _P = np.array(_d["P"]); _s = np.array(_d["s"])
_g = np.arange(0, 1500, 1.0); _x = np.interp(_g, _s, _P[:, 0]); _y = np.interp(_g, _s, _P[:, 1])
for _ in range(60):                                       # OSMの折れ線をなめらかな曲線に
    _x[1:-1] = .25 * _x[:-2] + .5 * _x[1:-1] + .25 * _x[2:]; _y[1:-1] = .25 * _y[:-2] + .5 * _y[1:-1] + .25 * _y[2:]
_h = np.unwrap(np.arctan2(np.gradient(_y), np.gradient(_x)))


def zr(s): return np.interp(s, [0, 240, 262, 385, 420, 600, 640, 1500], [-6.5, -5.2, -4.6, .15, .15, 5.6, 6.4, 6.6])   # レール頭頂の高さ (勾配は推定)


def P3(s, y=0.0, z=0.0):
    """線路座標 (s, 左向きy, z) → 街の座標。"""
    x0, y0, h = np.interp(s, _g, _x), np.interp(s, _g, _y), np.interp(s, _g, _h); return np.array([x0 - np.sin(h) * y, y0 + np.cos(h) * y, zr(s) + z]).T


def hd(s): return float(np.interp(s, _g, _h))


def photo(m, name, coord):
    b = json.load(open(f"{CD}/gsi/{name}.json")); mp = m.n("ShaderNodeMapping"); mp.inputs["Location"].default_value = (-b[0] / (b[2] - b[0]), -b[1] / (b[3] - b[1]), 0); mp.inputs["Scale"].default_value = (1 / (b[2] - b[0]), 1 / (b[3] - b[1]), 1)
    m.l(coord, mp.inputs[0]); t = m.n("ShaderNodeTexImage", image=bpy.data.images.load(f"{CD}/gsi/{name}.jpg"), extension="EXTEND"); m.l(mp.outputs[0], t.inputs[0]); return t.outputs[0]


def mats_city():
    M = {}
    m = NT("ground"); p = m.geo("Position"); hi = photo(m, "hi", p); lo = photo(m, "mid", p); s = m.sep(p)
    dx = m.math("MAXIMUM", m.math("ABSOLUTE", m.math("SUBTRACT", s[0], 29.)), m.math("ABSOLUTE", m.math("SUBTRACT", s[1], 75.))); f = m.ramp(dx, 640, 760)
    c = m.mix(f, hi, lo); hs = m.n("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = 1.15; hs.inputs["Value"].default_value = .55; m.l(c, hs.inputs["Color"]); g = m.n("ShaderNodeGamma"); g.inputs[1].default_value = 1.35; m.l(hs.outputs[0], g.inputs[0])
    m.set(Base_Color=m.mix(1, g.outputs[0], (1.12, 1.0, .88), "MULTIPLY"), Roughness=.9, Specular_IOR_Level=.2); M["ground"] = m.mat
    # 建物: 上向きの面は空中写真、壁は階高3m・柱間約2.2mの窓割りを手続き的に
    m = NT("bldg"); p = m.geo("Position"); hi = photo(m, "hi", p); lo = photo(m, "mid", p); q = m.sep(p); N = m.sep(m.geo("True Normal")); rnd = m.attr("rnd"); rn2 = m.attr("rnd2"); h0 = m.attr("top")
    dx = m.math("MAXIMUM", m.math("ABSOLUTE", m.math("SUBTRACT", q[0], 29.)), m.math("ABSOLUTE", m.math("SUBTRACT", q[1], 75.))); roof = m.mix(m.ramp(dx, 640, 760), hi, lo)
    hs = m.n("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value = .95; hs.inputs["Value"].default_value = .60; m.l(roof, hs.inputs["Color"]); g = m.n("ShaderNodeGamma"); g.inputs[1].default_value = 1.5; m.l(hs.outputs[0], g.inputs[0]); roof = m.mix(1, g.outputs[0], (1.06, .96, .86), "MULTIPLY")
    u = m.math("ADD", m.math("MULTIPLY", q[0], m.math("MULTIPLY", N[1], -1.0)), m.math("MULTIPLY", q[1], N[0])); u = m.math("ADD", u, m.math("MULTIPLY", rnd, 50.))
    fu = m.math("FRACT", m.math("DIVIDE", u, m.math("ADD", 1.7, m.math("MULTIPLY", rn2, 1.5)))); fv = m.math("FRACT", m.math("DIVIDE", m.math("SUBTRACT", q[2], .4), 3.0))
    box = lambda f, a, b_: m.math("MULTIPLY", m.math("GREATER_THAN", f, a), m.math("LESS_THAN", f, b_)); win = m.math("MULTIPLY", box(fu, .24, .78), box(fv, .30, .72))
    cid = m.n("ShaderNodeTexWhiteNoise", noise_dimensions="3D"); cb = m.n("ShaderNodeCombineXYZ"); m.l(m.math("FLOOR", m.math("DIVIDE", u, 2.4)), cb.inputs[0]); m.l(m.math("FLOOR", m.math("DIVIDE", q[2], 3.0)), cb.inputs[1]); m.l(rnd, cb.inputs[2]); m.l(cb.outputs[0], cid.inputs[0]); has = m.math("GREATER_THAN", cid.outputs[0], .30)
    ra = m.n("ShaderNodeValToRGB"); m.l(rnd, ra.inputs[0]); e = ra.color_ramp.elements; e[0].color = (.52, .49, .44, 1); e[1].color = (.26, .24, .22, 1)
    for pos, c in ((.18, (.40, .36, .31)), (.34, (.60, .58, .55)), (.5, (.33, .28, .24)), (.64, (.48, .47, .47)), (.8, (.22, .17, .14)), (.9, (.55, .47, .37))): x = e.new(pos); x.color = (*c, 1)
    st = m.ramp(m.noise(p, .55, 4, .6, (1, 1, .15)), .3, .75, 1.0, .72); wall = m.mix(1, ra.outputs[0], st, "MULTIPLY"); bal = m.math("MULTIPLY", box(fv, .05, .28), m.math("GREATER_THAN", rn2, .55)); wall = m.mix(m.math("MULTIPLY", bal, .35), wall, (.62, .61, .60))
    w = m.math("MULTIPLY", win, has); c = m.mix(w, wall, (.035, .042, .050)); up = m.ramp(N[2], .25, .45); m.set(Base_Color=m.mix(up, c, roof), Roughness=m.mix(m.math("MULTIPLY", w, m.math("SUBTRACT", 1, up)), .82, .12)); M["bldg"] = m.mat
    M["deck"] = textured("deck", "gravel_stones", .9, (.72, .62, .54), 1, .70, (.85, 1), 0, .6, .03, coord="Object"); M["wallc"] = textured("wallc", "precast_concrete_wall", .25, (1, .99, .97), 1, 1.05, (.6, .9), 0, .2, .01, ((.16, .14, .12), .40, .8)); M["slope"] = textured("slope", "dirty_concrete", .2, (.8, .8, .75), 1, .6, (.8, 1), 0, .4, .02)
    M["railc"] = flat("railc", (.42, .39, .36), .28, 1.0); M["sleep"] = textured("sleep", "dirty_concrete", .9, (.80, .72, .64), .9, .52, (.8, 1), 0, .3, .003, ((.075, .058, .045), .55, 2.6)); M["pole"] = flat("pole", (.50, .52, .53), .45, .3); M["wire"] = flat("wire", (.05, .05, .05), .4, .6)
    return M


def plain_buildings(M):
    d = np.load(f"{CD}/city/plain.npz"); V = d["V"].copy(); V[:, :, 2] -= Z0; bid = d["bid"]; ids, inv = np.unique(bid, return_inverse=True); rng = np.random.default_rng(1); r1 = rng.random(len(ids)); r2 = rng.random(len(ids)); top = np.zeros(len(ids)); np.maximum.at(top, inv, V[:, :, 2].max(1))
    # 線路敷 (幅約11m) にかかる小建物は除く
    c = np.zeros((len(ids), 2)); n = np.bincount(inv); 
    for k in (0, 1): c[:, k] = np.bincount(inv, V[:, :, k].mean(1)) / n
    dd = np.array([np.hypot(_x[262:900] - a, _y[262:900] - b).min() for a, b in c]); ok = (dd > 7.5)[inv]; V = V[ok]; inv = inv[ok]
    me = bpy.data.meshes.new("plain"); k = len(V); me.vertices.add(3 * k); me.vertices.foreach_set("co", V.reshape(-1).astype(np.float32)); me.loops.add(3 * k); me.loops.foreach_set("vertex_index", np.arange(3 * k, dtype=np.int32)); me.polygons.add(k); me.polygons.foreach_set("loop_start", np.arange(0, 3 * k, 3, dtype=np.int32))
    for nm, a in (("rnd", r1), ("rnd2", r2), ("top", top)): me.attributes.new(nm, "FLOAT", "POINT").data.foreach_set("value", np.repeat(a[inv], 3).astype(np.float32))
    me.materials.append(M["bldg"]); me.update(calc_edges=True); o = bpy.data.objects.new("plain", me); bpy.context.scene.collection.objects.link(o); return o


def tex_buildings(bright=.9):
    out = []
    for p in sorted(glob.glob(f"{CD}/city/tex_*.npz")):
        d = np.load(p); V = d["V"].copy(); V[:, :, 2] -= Z0; uv = d["uv"].copy(); uv[:, :, 1] = 1 - uv[:, :, 1]; k = len(V); me = bpy.data.meshes.new("tex"); me.vertices.add(3 * k); me.vertices.foreach_set("co", V.reshape(-1)); me.loops.add(3 * k); me.loops.foreach_set("vertex_index", np.arange(3 * k, dtype=np.int32)); me.polygons.add(k); me.polygons.foreach_set("loop_start", np.arange(0, 3 * k, 3, dtype=np.int32))
        me.uv_layers.new(name="UV").data.foreach_set("uv", uv.reshape(-1).astype(np.float32)); m = NT("tex"); t = m.n("ShaderNodeTexImage", image=bpy.data.images.load(p[:-4] + ".jpg")); g = m.n("ShaderNodeGamma"); g.inputs[1].default_value = 1.15; m.l(t.outputs[0], g.inputs[0]); m.set(Base_Color=m.mix(1, g.outputs[0], (bright,) * 3, "MULTIPLY"), Roughness=.55)
        me.materials.append(m.mat); me.update(calc_edges=True); o = bpy.data.objects.new("tex", me); bpy.context.scene.collection.objects.link(o); out.append(o)
    return out


def ground(M, size=6000):
    b = MB(); q = np.r_[-3000, np.linspace(-800, 850, 34), 3000]; V = [(x, y, 0) for x in q for y in q]; n = len(q); s = np.arange(250, 420, 2.)
    F = []
    for i in range(n - 1):
        for j in range(n - 1): F.append((i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1))
    b.add(V, F, M["ground"]); return b.obj("ground", 0, fix=False)


def line(M, s0=262., s1=900., ds=2.0, detail=(560, 760)):
    """複線の路盤・まくらぎ・レール・側壁・架線柱。左側 (y=0) が下り線、上り線は右へ3.8m。"""
    b = MB(); ss = np.arange(s0, s1 + .1, ds)
    def strip(y0, z0, y1, z1, m, f=None):
        a = P3(ss, y0, 0); c = P3(ss, y1, 0); a[:, 2] = z0(ss) if callable(z0) else zr(ss) + z0; c[:, 2] = z1(ss) if callable(z1) else zr(ss) + z1; n = len(ss); b.add(np.vstack([a, c]), np.array([[i, i + 1, i + 1 + n, i + n] for i in range(n - 1)]), m)
    strip(2.6, -.20, -6.4, -.20, M["deck"]); gz = lambda s: np.minimum(zr(s) - .3, 0 * s - .05)
    strip(2.6, -.20, 2.75, .30, M["wallc"]); strip(2.75, .30, 2.95, .30, M["wallc"]); strip(2.95, .30, 2.95, gz, M["wallc"])
    strip(-6.4, -.20, -6.4, 1.10, M["wallc"]); strip(-6.4, 1.10, -6.62, 1.10, M["wallc"]); strip(-6.62, 1.10, -6.62, gz, M["wallc"])
    a = np.arange(s0, s1, 2.); 
    for q in a[(a > 420)]: p = P3(q, -6.66, .2); b.box((.05, .04, 1.7), p, M["slope"], .005, rot("z", hd(q)))
    for yc in (0., -3.8):
        for q in np.arange(max(s0, detail[0] - 60), min(s1, detail[1] + 60), .60): b.box((.23, 2.3, .10), P3(q, yc, -.205), M["sleep"], .012, rot("z", hd(q)))
        for sg in (-1, 1):
            fr = []; 
            for q in ss: h = hd(q); fr.append((P3(q, yc + sg * .75, 0), np.array([-math.sin(h), math.cos(h), 0]), np.array([0, 0, 1.])))
            b.sweep(np.array([(-.032, 0), (.032, 0), (.032, -.035), (.009, -.045), (.009, -.12), (.06, -.15), (-.06, -.15), (-.009, -.12), (-.009, -.045), (-.032, -.035)]), fr, M["railc"])
    for q in np.arange(s0 + 14, s1, 36.):                 # 架線柱 + 片持ちビーム + き電・架線
        h = rot("z", hd(q)); p0 = P3(q, 3.4, 3.4); b.cyl(.16, 7.9, p0, M["pole"], "z", 20, .02); p1 = P3(q, -6.95, 3.4); b.cyl(.16, 7.9, p1, M["pole"], "z", 20, .02); b.tube([P3(q, 3.4, 6.7), P3(q, -6.95, 6.7)], .11, M["pole"], 12)
        for yc in (0., -3.8): b.tube([P3(q, yc + 1.1, 6.6), P3(q, yc + .9, 5.4), P3(q, yc - .2, 5.15)], .025, M["pole"], 8); b.tube([P3(q, yc + .9, 6.3), P3(q, yc - .1, 5.95)], .02, M["pole"], 8)
    for yc in (0., -3.8):
        b.tube([P3(q, yc, 5.05) for q in np.arange(s0, s1, 6.)], .010, M["wire"], 5); b.tube([P3(q, yc, 5.95 - .55 * np.sin(np.pi * ((q - s0 - 14) % 36) / 36)) for q in np.arange(s0, s1, 3.)], .010, M["wire"], 5)
    b.tube([P3(q, 3.4, 7.1) for q in np.arange(s0, s1, 6.)], .016, M["wire"], 5); b.tube([P3(q, -6.95, 7.1) for q in np.arange(s0, s1, 6.)], .016, M["wire"], 5)
    return b.obj("line", 30, fix=False)


def ballast_near(MK, s0, s1, base=500.):
    """近景用の本物の砕石 (まくらぎ間隔 0.6m のタイルを並べる)。base=まくらぎ割付の起点。"""
    import kit_track as K
    h = lambda y: -.178 - .10 * np.clip((np.abs(y) - 1.45) / .85, 0, 1) ** 1.4 + .012 * np.sin(y * 7); hole = lambda x, y, r: (np.abs(x) < .118 + r * .55) & (np.abs(y) < 1.16 + r * .5) | (np.abs(np.abs(y) - .7535) < .06) & (np.abs(x) < .15); T_ = [K.ballast_tile(MK, f"cbal{k}", -1.95, 2.0, h, hole, 70 + k, 760) for k in range(2)]; r = np.random.default_rng(4)
    for q in np.arange(base + .6 * math.ceil((s0 - base) / .6), s1, .60):
        for yc in (0., -3.8): i = inst(T_[r.integers(2)], "cb", P3(q, yc, 0), rotz=hd(q) + (math.pi if r.random() < .5 else 0))


def trackfn(): return (lambda s: 0.0), (lambda s: 0.0)


def place(o, s, y=0.0, z=0.0, half=0.0, frame=None, tilt=(0, 0, 0)):
    """車両などを線路上 s に置く (half: 台車中心間の半分で弦をとる)。"""
    if half: a, b = P3(s + half, y, z), P3(s - half, y, z); d = a - b; c = (a + b) / 2; e = (tilt[0], -math.asin(d[2] / np.linalg.norm(d)) + tilt[1], math.atan2(d[1], d[0]) + tilt[2])
    else: c = P3(s, y, z); e = (tilt[0], tilt[1], hd(s) + tilt[2])
    o.location = c; o.rotation_euler = e
    if frame is not None: o.keyframe_insert("location", frame=frame); o.keyframe_insert("rotation_euler", frame=frame)


def sun(elev=19., az=138., power=5.5, col=(1.0, .82, .62), size=.6):
    l = bpy.data.lights.new("sun", "SUN"); l.energy = power; l.color = col; l.angle = math.radians(size); o = bpy.data.objects.new("sun", l); bpy.context.scene.collection.objects.link(o)
    a = math.radians(az); d = Vector((math.sin(a) * math.cos(math.radians(elev)), math.cos(a) * math.cos(math.radians(elev)), math.sin(math.radians(elev)))); o.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); return o


def sky(elev=19., az=138., strength=.22):
    w = bpy.context.scene.world; t = w.node_tree; s = t.nodes.new("ShaderNodeTexSky")
    for k in ("MULTIPLE_SCATTERING", "NISHITA", "HOSEK_WILKIE"):
        try: s.sky_type = k; break
        except TypeError: pass
    for k, v in (("sun_elevation", math.radians(elev)), ("sun_rotation", math.radians(az)), ("sun_disc", False), ("air_density", 1.3), ("aerosol_density", 2.0), ("dust_density", 2.0)):
        try: setattr(s, k, v)
        except AttributeError: pass
    t.links.new(s.outputs[0], t.nodes["Background"].inputs[0]); t.nodes["Background"].inputs[1].default_value = strength; return s
