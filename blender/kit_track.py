"""線路・分岐器・砕石・トンネル。レール断面と線形は sim/ と同じ値を使う。
s=0: 分岐器 (トングレール) 先端。列車は左後ろの分岐側から来て (背向)、s>0 の本線へ出る。s>0 は左カーブ R=250m。"""
from kit_core import *
from profiles import rail_profile, RAIL_H as RH, GAUGE as GG

R_ = 250.0; KINK = .020; W_ = .3; G = GG / 1000.0; ZS = -.163       # ZS: まくらぎ上面


def off(s):
    """分岐側〜本線の線路中心 (左が正, m)。sim の al と同じ折れ角 (0.6mで丸め) + 曲線。"""
    s = np.asarray(s, float); return KINK * W_ * np.logaddexp(0, -s / W_) + s * s / (2 * R_)


def offM(s):
    s = np.asarray(s, float); return np.where(s > 0, s * s / (2 * R_), 0.0)


def head(s, f=off): return np.arctan((f(s + .02) - f(s - .02)) / .04)


def gw(s, widen=2.5): return (5.0 + widen * np.exp(-((np.asarray(s, float) + .5) / 2.0) ** 2)) / 1000.0


def rail_section(n=10):
    """(u, z, t): u=軌間線から外向きの距離, z, t=走行面の横座標 (側面は9)。1/40傾斜込み。"""
    P = rail_profile(n); a = math.atan(1 / 40.0); c, s = math.cos(a), math.sin(a)
    Q = (P + [0, RH]) @ np.array([[c, s], [-s, c]]) - [0, RH]; Q[:, 1] -= Q[:, 1].max()
    z = Q[:, 1]; left = Q[(Q[:, 0] < 0) & (z < -13) & (z > -30)]; face = np.interp(-14, left[np.argsort(left[:, 1]), 1], left[np.argsort(left[:, 1]), 0])
    t = np.where((P[:, 1] > -13.5), P[:, 0], 9000.0)
    return np.c_[(Q[:, 0] - face) / 1000, Q[:, 1] / 1000, t / 1000]


def mats_track():
    M = {}
    def rail(name, corner):
        m = NT(name); v = m.coord(); a = m.attr("arc"); ab = m.math("ABSOLUTE", m.math("SUBTRACT", a, -.004 if corner else .0))
        n = m.noise(v, 60, 4, .6, (.25, 1, 1)); wob = m.math("MULTIPLY", m.math("SUBTRACT", m.noise(v, 5, 3), .5), .010)
        band = m.ramp(m.math("ADD", ab, wob), .0205 if not corner else .0265, .0245 if not corner else .0300, 1, 0)
        sc = m.noise(v, 260, 3, .6, (.03, 1, 1)); shiny = m.mix(m.ramp(sc, .35, .7), (.66, .645, .62), (.43, .415, .395))
        rst = m.tex(v, "rust_coarse_01", "Diffuse", 2.4); rst = m.mix(1.0, rst, (.27, .255, .245), "MULTIPLY"); rst = m.mix(m.math("MULTIPLY", m.ramp(m.noise(v, 9, 5), .35, .7), .75), rst, (.075, .058, .046))
        edge = m.ramp(a, .5, .02, 0, 1); c0 = m.mix(m.math("MULTIPLY", edge, .55), rst, (.115, .098, .086))
        m.set(Base_Color=m.mix(band, c0, shiny), Metallic=m.ramp(band, 0, 1, .12, 1.0), Roughness=m.ramp(band, 0, 1, .72, .19), Normal=m.bump(m.mix(band, m.noise(v, 130, 5), m.math("MULTIPLY", sc, .25)), .22, .0010), Anisotropic=.0)
        return m.mat
    M["rail"] = rail("rail", False); M["railo"] = rail("rail_outer", True)
    m = NT("scar"); v = m.coord(); a = m.attr("arc"); sc = m.noise(v, 420, 3, .7, (.05, 1, 1)); m.set(Base_Color=m.mix(m.ramp(sc, .3, .7), (.93, .91, .88), (.60, .57, .53)), Metallic=1.0, Roughness=.30, Normal=m.bump(sc, .7, .0006)); M["scar"] = m.mat
    m = NT("plate"); v = m.coord(); f = m.ramp(m.noise(v, 12, 5), .4, .65); up = m.ramp(m.sep(m.geo("Normal"))[2], .6, .95)
    c = m.mix(f, (.20, .17, .145), (.085, .060, .044)); m.set(Base_Color=c, Metallic=m.math("MULTIPLY", up, .6), Roughness=m.ramp(f, 0, 1, .34, .75), Normal=m.bump(m.noise(v, 90, 4), .25, .001)); M["plate"] = m.mat
    M["clip"] = textured("clip", "rust_coarse_01", 4, (.30, .27, .25), 1, .8, (.5, .85), .25, .3, .001)
    M["pc"] = textured("pc", "dirty_concrete", .9, (.72, .66, .60), .95, .40, (.7, .95), 0, .35, .003, ((.060, .046, .036), .80, 2.6))
    M["ffu"] = textured("ffu", "concrete_layers_02", .7, (.52, .40, .30), 1.0, .42, (.65, .9), 0, .35, .003, ((.060, .048, .040), .65, 3.0))
    m = NT("stone"); rnd = m.geo("Random Per Island"); v = m.coord(); tx = m.tex(v, "gray_rocks", "Diffuse", 3.2)
    ra = m.n("ShaderNodeValToRGB"); m.l(rnd, ra.inputs[0]); e = ra.color_ramp.elements; e[0].color = (.070, .060, .052, 1); e[1].color = (.205, .180, .155, 1)
    for p, c in ((.25, (.115, .103, .093)), (.45, (.160, .128, .100)), (.62, (.090, .086, .082)), (.8, (.180, .150, .120))): x = e.new(p); x.color = (*c, 1)
    dust = m.ramp(m.sep(m.geo("Normal"))[2], -.1, .9); c = m.mix(.85, m.mix(1, ra.outputs[0], (1.7, 1.65, 1.6), "MULTIPLY"), tx, "MULTIPLY"); c = m.mix(m.math("MULTIPLY", dust, .40), c, (.092, .066, .048))
    m.set(Base_Color=c, Roughness=.88, Specular_IOR_Level=.3, Normal=m.bump(m.tex(v, "rock_2", "Displacement", 5.0, True), .5, .004)); M["stone"] = m.mat
    M["bed"] = textured("bed", "gravel_stones", 1.6, (.55, .47, .41), 1, .62, (.8, 1), 0, .8, .02)
    m = NT("wall"); v = m.coord("Object"); w = m.sep(v); c = m.tex(v, "concrete_wall_008", "Diffuse", .33); c = m.mix(1, c, (.50, .475, .45), "MULTIPLY")
    st = m.ramp(m.noise(v, 2.2, 6, .65, (1, 1, .12)), .48, .72); c = m.mix(m.math("MULTIPLY", st, .75), c, (.052, .043, .036)); low = m.ramp(w[2], 1.6, -.3); c = m.mix(m.math("MULTIPLY", low, .7), c, (.060, .048, .038))
    ef = m.ramp(m.noise(v, 5.5, 6, .7, (1, 1, .22)), .66, .74); c = m.mix(m.math("MULTIPLY", ef, .5), c, (.40, .37, .33))
    m.set(Base_Color=c, Roughness=m.ramp(m.noise(v, 3, 4), .3, .7, .55, .9), Normal=m.bump(m.tex(v, "concrete_wall_008", "Displacement", .33, True), .5, .012)); M["wall"] = m.mat
    M["cable"] = flat("cable", (.028, .027, .026), .55); M["cable2"] = flat("cable2", (.075, .070, .064), .6); M["bracket"] = textured("bracket", "rusty_metal_02", 2, (.40, .36, .32), 1, .6, (.5, .8), .3, .2, .001)
    M["tube"] = emis("tubelamp", (.86, .95, 1.0), 22.0); M["lampbody"] = flat("lampbody", (.55, .55, .52), .5); M["machine"] = textured("machine", "green_metal_rust", 1.5, (.9, .9, .9), 1, 1.0, (.4, .75), .0, .2, .002)
    M["rod"] = textured("rod", "rusty_metal_04", 3, (.7, .62, .56), 1, .9, (.3, .7), .6, .2, .001)
    return M


# ---------------------------------------------------------------- レール
def rail_obj(M, name, ss, f, side, mat, clamp=None, drop=None, extra=None, widen=2.5):
    """side=-1:右(外軌) +1:左。f(s)=線路中心。clamp(s)=これより外へ出ない y、drop(s)=頭部を下げる量。"""
    S = rail_section(); u, z, t = S.T; b = MB(); fr = []; pr = []
    for s in ss:
        y0 = float(f(s)) + side * (G / 2 + float(gw(s, widen)) / 2); y = y0 + side * u
        if extra is not None: y = y + float(extra(s))
        zz = z.copy()
        if clamp is not None:
            lim = float(clamp(s)); cut = y < lim if side < 0 else y > lim; y = np.where(cut, lim, y)
        if drop is not None: d = float(drop(s)); zz = np.where(zz > -.045, np.minimum(zz, -d), zz)
        pr.append(np.c_[y, zz]); fr.append(((s, 0, 0), np.array([0, 1., 0]), np.array([0, 0, 1.])))
    b.sweep(pr, fr, mat); b.A[-1] = np.tile(-t if side < 0 else -t, len(ss)); b.A[-1] = np.where(np.abs(b.A[-1]) > 1, 9.0, b.A[-1])
    return b.obj(name, 28, fix=False)


def rails(M, s0=-30., s1=45., branch=True, step=.25, near=(-4, 9), widen=2.5):
    ss = np.unique(np.r_[np.arange(s0, near[0], .5), np.arange(near[0], near[1], .05), np.arange(near[1], s1 + .1, .5)]); out = []
    gf = lambda s: -(G / 2)
    if branch:
        out.append(rail_obj(M, "stock_R", ss, offM, -1, M["railo"], widen=0)); out.append(rail_obj(M, "stock_L", ss, off, 1, M["rail"]))
        sb = np.r_[ss[ss < .15], .15]; dr = lambda s: .004 + .012 * np.clip((s + .9) / 1.05, 0, 1) ** 1.5 if s > -.9 else (.004 * np.clip((s + 2.2) / 1.3, 0, 1))
        out.append(rail_obj(M, "tongue_R", sb, off, -1, M["railo"], clamp=lambda s: float(offM(s)) - G / 2 - .0025 + .0008, drop=dr))
        h = lambda s: -.150 * (1 - np.clip((-s) / 7.5, 0, 1)) ** 1.35; sl = ss[ss < .001]
        out.append(rail_obj(M, "tongue_L", sl, offM, 1, M["rail"], clamp=lambda s: float(off(s)) + G / 2 - .02, drop=dr, extra=h))
    else:
        out.append(rail_obj(M, "rail_R", ss, off, -1, M["railo"], widen=widen)); out.append(rail_obj(M, "rail_L", ss, off, 1, M["rail"], widen=widen))
    return out


def scar(M, s0=1.0, s1=6.3, n=500):
    """フランジがレール頭頂を斜めに横切った跡 (推定)。1m地点の軌間側の角から始まり、外側の縁へ抜ける。"""
    s = np.linspace(s0, s1, n); S = rail_section(20); top = S[(S[:, 2] < 1)]; o = np.argsort(top[:, 0]); u, z = top[o, 0], top[o, 1]
    p = np.clip((s - s0) / (s1 - s0), 0, 1); uc = .0035 + .058 * p ** 1.15; rng = np.random.default_rng(4)
    b = MB()
    def strip(du, w, a, b_, jit):
        m = (s >= a) & (s <= b_); q = s[m]; c = uc[m] + du + jit * np.interp(q, np.arange(0, 9, .13), rng.normal(size=70)); ww = w * np.clip(np.minimum(q - a, b_ - q) / .05, .05, 1) * (.75 + .5 * np.interp(q, np.arange(0, 9, .06), rng.random(150)))
        V = []; k = 5
        for i in range(len(q)):
            uu = c[i] + ww[i] * np.linspace(-.5, .5, k); zz = np.interp(uu, u, z) + .00025 + .0005 * np.array([1.4, -.0, -.3, 0, 1.4]) * (w > .0025); y = offM(q[i]) - G / 2 - uu; V += [(q[i], yy, h) for yy, h in zip(y, zz)]
        n_ = len(q); I, J = np.meshgrid(np.arange(n_ - 1), np.arange(k - 1), indexing="ij"); F = np.stack([I * k + J, (I + 1) * k + J, (I + 1) * k + J + 1, I * k + J + 1], -1).reshape(-1, 4); b.add(V, F, M["scar"])
    strip(0, .0048, s0, s1, .0004); strip(.0042, .0012, s0 + .25, s1 - .7, .0004); strip(-.0036, .0009, s0 + .6, s1 - 1.6, .0004)
    for k in range(9): a = s0 + .1 + rng.random() * 3.5; strip(rng.uniform(-.006, .008), .0006, a, a + rng.uniform(.15, .5), .0002)
    return b.obj("scar", 40, fix=False)


# ---------------------------------------------------------------- まくらぎ・締結装置
def bays(s0, s1): return np.arange(round(s0 / .6) * .6 + .3, s1, .6)


def pc_sleeper(M):
    b = MB(); L = 2.40
    x = np.array([-L / 2, -1.02, -.95, -.52, -.40, .40, .52, .95, 1.02, L / 2]); top = np.array([-.012, -.004, 0, 0, -.018, -.018, 0, 0, -.004, -.012]); wt = np.array([.185, .19, .19, .19, .172, .172, .19, .19, .19, .185]) / 2
    pr = [np.array([(-w, z), (-w + .008, z + .0), (w - .008, z), (w, z - .008), (w + .035, -.17), (-w - .035, -.17), (-w, z - .008)])[[1, 2, 3, 4, 5, 6]] for w, z in zip(wt, top)]
    b.sweep(pr, [((0, a, ZS), np.array([1., 0, 0]), np.array([0, 0, 1.])) for a in x], M["pc"]); return b


def clip_set(b, M, y, side, sx=0.0, c=1.0, s=0.0):
    """レール1本分の締結 (板ばね+ボルト)。y=レール中心, side=傾き側。"""
    for o in (1, -1):
        a = catmull([(.026, .0125), (.040, .016), (.056, .030), (.078, .034), (.098, .022), (.108, .003)], 4); w = .042
        P = [np.r_[a, a[::-1] - [0, .007]]] * 2
        V = [((x), y + o * p[0], ZS + .010 + p[1]) for x in (sx - w, sx + w) for p in P[0]]; k = len(P[0]); F = [np.array([[i, (i + 1) % k, (i + 1) % k + k, i + k] for i in range(k)]), np.arange(k)[None], np.arange(k)[None] + k]
        mi = b._mi(M["clip"]); b.V.append(np.array(V)); b.A.append(np.zeros(len(V))); [b.F.append((f + b.n, mi)) for f in F]; b.n += len(V)
        b.cyl(.021, .007, (sx, y + o * .078, ZS + .049), M["clip"], "z", 20, .001); b.bolt((sx, y + o * .078, ZS + .052), .0165, .017, M["clip"]); b.cyl(.0105, .05, (sx, y + o * .078, ZS + .070), M["clip"], "z", 14, .002)
    b.box((.19, .150, .010), (sx, y, ZS + .005), M["cable"], .002)


def sleepers_plain(M, s0, s1, name="sl"):
    """PCまくらぎ + 締結を1メッシュにしてインスタンス化。"""
    b = pc_sleeper(M)
    for sd in (1, -1): clip_set(b, M, sd * (G / 2 + .036), sd)
    src = b.obj(name, 30); src.hide_render = True; out = []
    for s in bays(s0, s1): out.append(inst(src, name + "_i", (s, float(off(s)), 0), rotz=float(head(s))))
    return out


def sleepers_switch(M, s0=-24., s1=0.0):
    """分岐器用の長いまくらぎ・床板・レールブレス・転てつ棒・転てつ機。"""
    b = MB(); rng = np.random.default_rng(2)
    for s in bays(s0, s1):
        yl = float(off(s)) + 1.28; yr = -1.28; b.box((.235, yl - yr, .20), (s, (yl + yr) / 2, ZS - .10), M["ffu"], .008, rot("z", rng.uniform(-.004, .004)))
        for y in ({-G / 2 - .035, float(off(s)) + G / 2 + .035}):
            sd = -1 if y < 0 else 1; b.box((.165, .46, .018), (s, y - sd * .085, ZS + .009), M["plate"], .003)
            b.prism([(0, 0), (.115, 0), (.115, .014), (.03, .085), (0, .098)] if sd > 0 else [(0, 0), (-.115, 0), (-.115, .014), (-.03, .085), (0, .098)], .040, M["clip"], "yz", (s, y + sd * .028, ZS + .018), .004)
            for dx in (-.058, .058): b.bolt((s + dx, y + sd * .125, ZS + .018), .0165, .020, M["clip"]); b.bolt((s + dx, y - sd * .275, ZS + .018), .0165, .020, M["clip"])
        if s < -9:
            for y in (float(off(s)) - G / 2 - .035, G / 2 + .035): b.box((.165, .36, .018), (s, y, ZS + .009), M["plate"], .003)
    for s in (-.34, -1.55):
        y0 = float(off(s)) - G / 2 + .015; y1 = G / 2 - .165 + .02 * abs(s)
        b.box((.075, y1 - y0, .022), (s, (y0 + y1) / 2, -.105), M["rod"], .004)
        for y in (y0 + .03, y1 - .03): b.box((.10, .09, .05), (s, y, -.095), M["rod"], .006); b.bolt((s, y, -.070), .015, .018, M["clip"])
    b.tube([(-.34, -G / 2 - .02, -.125), (-.34, -1.62, -.125)], .018, M["rod"], 14); b.tube([(-.20, -G / 2 - .02, -.125), (-.20, -1.62, -.125)], .012, M["rod"], 12)
    b.box((.86, .46, .25), (-.28, -1.88, -.045), M["machine"], .02); b.box((.80, .40, .03), (-.28, -1.88, .092), M["machine"], .01); b.box((1.0, .62, .04), (-.28, -1.86, -.185), M["plate"], .004)
    for x in (-.62, .06): b.bolt((x, -1.88 + .16, .108), .014, .016, M["clip"]); b.bolt((x, -1.88 - .16, .108), .014, .016, M["clip"])
    b.tube([(-.70, -1.88, -.05), (-.95, -1.95, -.10), (-1.2, -2.12, -.17)], .022, M["cable"], 12)
    return b.obj("switch", 30)


# ---------------------------------------------------------------- 砕石
def stone_variants(k=10, sub=2, seed=1):
    import bmesh
    rng = np.random.default_rng(seed); out = []
    for i in range(k):
        bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0); V = np.array([v.co[:] for v in bm.verts]); F = np.array([[v.index for v in f.verts] for f in bm.faces]); bm.free()
        V *= rng.uniform(.75, 1.2, 3)
        for _ in range(11):
            n = rng.normal(size=3); n /= np.linalg.norm(n); d = rng.uniform(.52, .80); V -= np.maximum(0, V @ n - d)[:, None] * n
        V += rng.normal(scale=.012, size=V.shape); V /= np.abs(V).max(0).mean(); out.append((V, F))
    return out


def ballast_tile(M, name, y0, y1, height, hole, seed, dens=880, lx=.6, sizes=(.017, .031), stray=.015):
    """まくらぎ1間隔 (0.6m) 分の砕石。height(y)=上面、hole(x,y)=置かない場所。"""
    rng = np.random.default_rng(seed); hi = stone_variants(10, 2, seed); lo = stone_variants(6, 1, seed + 50); n = int(dens * lx * (y1 - y0)); Vs = []; Fs = []; c = 0
    for layer in (0, 1):
        x = rng.uniform(-lx / 2, lx / 2, n); y = rng.uniform(y0, y1, n); r = rng.uniform(*sizes, n) * (1 if layer else 1.15); z = height(y) - r * .55 - (0 if layer else .024) + rng.normal(scale=.006, size=n)
        keep = ~hole(x, y, r)
        for i in np.where(keep)[0]:
            V, F = hi[rng.integers(10)] if layer else lo[rng.integers(6)]
            q = rng.normal(size=4); q /= np.linalg.norm(q); w, a, b, d = q
            R = np.array([[1 - 2 * (b * b + d * d), 2 * (a * b - d * w), 2 * (a * d + b * w)], [2 * (a * b + d * w), 1 - 2 * (a * a + d * d), 2 * (b * d - a * w)], [2 * (a * d - b * w), 2 * (b * d + a * w), 1 - 2 * (a * a + b * b)]])
            P = (V * r[i]) @ R.T; P[:, 2] *= .85; Vs.append(P + [x[i], y[i], z[i]]); Fs.append(F + c); c += len(V)
    b = MB(); b.add(np.concatenate(Vs), np.concatenate(Fs), M["stone"]); o = b.obj(name, 24, fix=False); o.hide_render = True; return o


def ballast(M, s0, s1, ymin=-2.35, ymax=2.6, dens=880, nvar=2, switch=True):
    def hgt(y): return -.183 - .15 * np.clip((np.abs(y) - 1.45) / .85, 0, 1) ** 1.4 + .012 * np.sin(y * 7)
    in_sl = lambda x, half: np.abs(np.abs(x) - 0) < half
    out = []; pl = []; sw = []
    for v in range(nvar):
        pl.append(ballast_tile(M, f"balP{v}", ymin, ymax, hgt, lambda x, y, r: (np.abs(x) < .125 + r * .55) & (np.abs(y) < 1.21 + r * .5) | (np.abs(np.abs(y) - .7535) < .07) & (np.abs(x) < .16), 10 + v, dens))
        if switch: sw.append(ballast_tile(M, f"balS{v}", ymin, ymax, lambda y: -.186 - .10 * np.clip((-y - 1.5) / .8, 0, 1), lambda x, y, r: (np.abs(x) < .122 + r * .55) & (y > -1.30) | (np.abs(y + 1.88) < .30) * 0 > 0, 30 + v, dens))
    rng = np.random.default_rng(0)
    for s in bays(s0, s1):
        src = (sw if s < 0 and switch else pl)[rng.integers(nvar)]
        out.append(inst(src, "bal", (s, float(off(s)) if s > 0 or not switch else 0.0, 0), rotz=float(head(s)) if s > 0 or not switch else 0.0))
    b = MB(); ss = np.arange(s0 - 25, s1 + 40, 1.0); yy = np.array([-3.2, -2.3, -1.4, 0, 1.4, 2.6, 9.0]); V = [(s, y + float(offM(s)), -.215 - (.12 if abs(y) > 2 else 0)) for s in ss for y in yy]; k = len(yy)
    b.add(V, np.array([[i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1] for i in range(len(ss) - 1) for j in range(k - 1)]), M["bed"]); out.append(b.obj("bed", 0, fix=False)); return out


# ---------------------------------------------------------------- トンネル
def tunnel(M, s0=-26., s1=90., yr=-2.55, yl=7.2, zc=5.1, lamp_gap=6.0, columns=True, portal=True):
    b = MB(); ss = np.arange(s0, s1 + .1, 1.0); fr = lambda y, z: [(s, float(offM(s)) + y, z) for s in ss]
    def ribbon(y0, z0, y1, z1, m):
        V = fr(y0, z0) + fr(y1, z1); n = len(ss); b.add(V, np.array([[i, i + 1, i + 1 + n, i + n] for i in range(n - 1)]), m)
    ribbon(yr, -.45, yr, zc, M["wall"]); ribbon(yr, zc, yl, zc, M["wall"]); ribbon(yl, zc, yl, -.45, M["wall"])
    V = [(s0, yr, -.5), (s0, yl, -.5), (s0, yl, zc), (s0, yr, zc)]; b.add(V, np.array([[0, 1, 2, 3]]), M["cable"])
    for s in np.arange(s0 + .7, s1, 5.4): b.box((.05, .012, zc + .4), (s, float(offM(s)) + yr + .004, zc / 2 - .2), M["cable"], .002)
    if columns:
        for s in np.arange(math.ceil(2.4), s1, 3.0): b.box((.36, .36, zc + .5), (s, float(offM(s)) + 2.75, zc / 2 - .2), M["wall"], .03)
        ribbon(2.57, 4.45, 2.93, 4.45, M["wall"]); ribbon(2.57, 4.45, 2.57, zc, M["wall"]); ribbon(2.93, 4.45, 2.93, zc, M["wall"])
    # 壁のケーブルと受け金具、トラフ
    rng = np.random.default_rng(3); zz = [1.02, 1.20, 1.38, 1.56, 1.80, 2.02]; sc = np.arange(s0, s1, .25)
    for i, z in enumerate(zz):
        r = [.026, .020, .032, .016, .024, .012][i]; ph = rng.random(); b.tube(np.c_[sc, offM(sc) + yr + .115 + .01 * np.sin(sc * 1.3 + i), z - .028 * np.abs(np.sin(np.pi * (sc / 1.5 + ph * .1)))], r, M["cable" if i % 2 else "cable2"], 8)
    for s in np.arange(s0 + .3, s1, 1.5): b.box((.045, .05, 1.18), (s, float(offM(s)) + yr + .035, 1.52), M["bracket"], .005); [b.box((.04, .16, .012), (s, float(offM(s)) + yr + .11, z - .030), M["bracket"], .003) for z in zz]
    b.sweep([np.array([(-.16, -.36), (.16, -.36), (.16, -.10), (-.16, -.10)])] * len(ss), [((s, float(offM(s)) + yr + .22, 0), np.array([0, 1., 0]), np.array([0, 0, 1.])) for s in ss], M["pc"])
    o = [b.obj("tunnel", 30, fix=False)]; L = MB(); lamps = []
    for s in np.arange(s0 + 2.0, s1, lamp_gap):
        y = float(offM(s)) + yr + .12; L.box((1.25, .09, .07), (s, y, 2.75), M["lampbody"], .01); L.cyl(.016, 1.18, (s, y + .03, 2.70), M["tube"], "x", 12, .003); lamps.append((s, y + .08, 2.66))
    o.append(L.obj("lamps", 30)); return o, lamps
