"""京急1500形 (推定モデル): 輪軸・軸箱・台車・車体。
出典のある寸法: 長さ18.000 / 幅2.830 / 高さ4.050 m (RA2013-8-3)、軸距2.100・フランジ角69.3° (RA2022-2-1, 京成7800形)。
窓割り・台車細部は報道映像の見え方に合わせた推定。"""
from kit_core import *
from profiles import wheel_profile

R0 = 0.430; WB = 2.100; HC = 6.000; HL = 9.000; PITCH = 18.000


# ---------------------------------------------------------------- 材質
def mats():
    M = {}
    # 削りたての踏面・フランジ: 細い旋盤目
    m = NT("tread"); a = m.attr("arc"); v = m.coord()
    g = m.math("SINE", m.math("MULTIPLY", a, 2 * math.pi / 0.0011)); g = m.math("MULTIPLY_ADD", g, .5)
    cv = m.n("ShaderNodeCombineXYZ"); m.l(a, cv.inputs[0]); ring = m.ramp(m.noise(cv.outputs[0], 260, 4, .7), .34, .66)   # 円周方向の筋 (断面の位置だけで決まるムラ)
    dirt = m.ramp(m.noise(v, 13, 6, .62), .50, .82); c = m.mix(ring, (.64, .625, .60), (.50, .485, .46)); c = m.mix(m.math("MULTIPLY", dirt, .45), c, (.36, .33, .30))
    m.set(Base_Color=c, Metallic=1.0, Roughness=m.math("ADD", m.ramp(ring, 0, 1, .19, .27), m.math("MULTIPLY", dirt, .07)), Normal=m.bump(g, .42, .00012)); M["tread"] = m.mat
    # 使い込んだ踏面 (1・2両目用)
    m = NT("tread_used"); v = m.coord(); st = m.ramp(m.noise(v, 14, 5, .6), .4, .7)
    m.set(Base_Color=m.mix(st, (.50, .48, .45), (.27, .24, .21)), Metallic=1.0, Roughness=m.ramp(m.noise(v, 40, 3), .3, .7, .22, .42)); M["tread_used"] = m.mat
    # リム側面
    m = NT("rim"); v = m.coord(); f = m.ramp(m.noise(v, 11, 7, .68), .36, .74)
    c = m.mix(f, (.275, .255, .23), (.19, .155, .125)); m.set(Base_Color=c, Metallic=m.ramp(f, 0, 1, .85, .1), Roughness=m.ramp(f, 0, 1, .36, .8), Normal=m.bump(m.noise(v, 160, 4), .25, .0006)); M["rim"] = m.mat
    # 車輪の板部: ほこりをかぶった茶灰色
    m = NT("disc"); v = m.coord(); c = m.tex(v, "rusty_metal_04", "Diffuse", 2.2); f = m.ramp(m.noise(v, 7, 5, .6), .35, .7)
    c = m.mix(1.0, c, (.42, .37, .33), "MULTIPLY"); c = m.mix(m.math("MULTIPLY", f, .75), c, (.115, .092, .072))
    m.set(Base_Color=c, Metallic=.25, Roughness=m.ramp(f, 0, 1, .48, .8), Normal=m.bump(m.noise(v, 90, 5), .3, .001)); M["disc"] = m.mat
    # 台車枠の塗装: 灰色 + 鉄粉の茶色
    m = NT("frame"); v = m.coord(); w = m.geo("Normal"); up = m.ramp(m.sep(w)[2], .2, .9)
    f = m.ramp(m.noise(v, 5, 6, .62), .38, .68); c = m.mix(f, (.085, .085, .083), (.105, .073, .050)); c = m.mix(m.math("MULTIPLY", up, .8), c, (.14, .108, .082))
    sc = m.ramp(m.noise(v, 45, 4, .7), .64, .72); c = m.mix(m.math("MULTIPLY", sc, .5), c, (.19, .17, .15))
    m.set(Base_Color=c, Metallic=.0, Roughness=m.ramp(m.noise(v, 20, 3), .3, .7, .45, .75), Normal=m.bump(m.noise(v, 70, 5), .22, .0012)); M["frame"] = m.mat
    m = NT("cast"); v = m.coord(); c = m.tex(v, "rust_coarse_01", "Diffuse", 3.0); c = m.mix(1.0, c, (.34, .30, .28), "MULTIPLY"); f = m.ramp(m.noise(v, 9, 5), .4, .65)
    m.set(Base_Color=m.mix(m.math("MULTIPLY", f, .7), c, (.075, .062, .052)), Metallic=.15, Roughness=m.ramp(f, 0, 1, .55, .78), Normal=m.bump(m.noise(v, 120, 5), .35, .001)); M["cast"] = m.mat
    M["spring"] = NT("spring").set(Base_Color=(.045, .042, .040), Roughness=.42, Coat_Weight=.2).mat
    M["rubber"] = flat("rubber", (.018, .018, .019), .62)
    m = NT("steel"); v = m.coord(); f = m.ramp(m.noise(v, 60, 4), .45, .7); m.set(Base_Color=m.mix(f, (.45, .43, .41), (.17, .12, .085)), Metallic=.9, Roughness=m.ramp(f, 0, 1, .32, .7)); M["steel"] = m.mat
    M["axle"] = textured("axle", "rusty_metal_04", 3.0, (.5, .42, .36), 1.0, .55, (.35, .8), .55, .2, .001)
    M["shoe"] = flat("shoe", (.06, .055, .05), .85)
    # 車体
    def paint(name, col, dirt=.35):
        m = NT(name); v = m.coord(); z = m.sep(v)[2]; low = m.ramp(z, 1.55, .9); n = m.ramp(m.noise(v, 3.0, 5, .6, (1, 1, .35)), .35, .75)
        d = m.math("MULTIPLY", m.math("ADD", m.math("MULTIPLY", low, .7), .10), n)
        c = m.mix(m.math("MULTIPLY", d, dirt * 1.6), col, (.10, .062, .042))
        m.set(Base_Color=c, Roughness=m.ramp(d, 0, .5, .20, .5), Coat_Weight=.35, Coat_Roughness=.06, Normal=m.bump(m.noise(v, 6, 2), .05, .004)); return m.mat
    M["red"] = paint("red", (.285, .0095, .022)); M["ivory"] = paint("ivory", (.74, .69, .60), .22)
    M["roof"] = textured("roof", "asphalt_02", 1.2, (.55, .54, .53), 1.0, .62, (.65, .95), 0, .25, .002, ((.05, .046, .042), .35, 1.4))
    M["gutter"] = flat("gutter", (.42, .39, .35), .6)
    M["ac"] = textured("ac", "dirty_concrete", .8, (.95, .84, .70), .9, .85, (.45, .75), 0, .05, .001, ((.20, .165, .13), .45, 2.2))
    M["black"] = flat("black", (.012, .012, .013), .35); M["dark"] = flat("dark", (.02, .02, .021), .7)
    M["cream"] = flat("cream", (.72, .67, .56), .45); M["seat"] = NT("seat").set(Base_Color=(.33, .025, .03), Roughness=.9, Sheen_Weight=.4).mat
    M["floor"] = flat("floor", (.33, .20, .11), .35); M["ceil"] = flat("ceil", (.78, .76, .72), .5); M["silver"] = flat("silver", (.62, .62, .62), .3, .9)
    M["lamp"] = emis("lamp", (1.0, .93, .82), 9.0)
    M["box"] = textured("box", "dirty_concrete", .7, (.80, .76, .68), .9, .95, (.4, .7), 0, .05, .001, ((.13, .10, .075), .55, 2.6))
    m = NT("glass"); fr = m.n("ShaderNodeFresnel", i_IOR=1.7); tr = m.n("ShaderNodeBsdfTransparent"); tr.inputs[0].default_value = (.62, .66, .66, 1)
    gl = m.n("ShaderNodeBsdfGlossy", i_Roughness=.015); mx = m.n("ShaderNodeMixShader"); m.l(fr.outputs[0], mx.inputs[0]); m.l(tr.outputs[0], mx.inputs[1]); m.l(gl.outputs[0], mx.inputs[2]); m.l(mx.outputs[0], m.out.inputs[0]); M["glass"] = m.mat
    M["head"] = emis("head", (1.0, .95, .85), 60.0); M["tail"] = emis("tail", (1.0, .02, .01), 12.0); M["sticker"] = flat("sticker", (.85, .86, .88), .4); M["blue"] = flat("blue", (.02, .05, .30), .4)
    return M


# ---------------------------------------------------------------- 輪軸
def wheel_section():
    """断面 (r, a): a=内面からの距離[m]。フランジ・踏面は simulation と同じ profiles.py。"""
    p = wheel_profile(18) / 1000.0
    outer = np.array([(.424, .1250), (.388, .1250), (.380, .1235), (.372, .1190), (.366, .1110), (.361, .1010), (.352, .0940)])
    web_o = catmull([(.340, .0905), (.300, .0850), (.250, .0800), (.205, .0850), (.170, .0980), (.148, .1180), (.139, .1400), (.136, .1520)], 5)
    hub = np.array([(.131, .1560), (.092, .1560)]); hubi = np.array([(.092, -.0220), (.133, -.0220), (.138, -.0170)])
    web_i = catmull([(.141, .0050), (.150, .0310), (.172, .0560), (.205, .0600), (.250, .0560), (.300, .0610), (.340, .0660), (.352, .0640)], 5)
    inner = np.array([(.362, .0520), (.368, .0300), (.373, .0100), (.380, .0020), (.388, .0000), (.424, .0000)])
    return np.c_[R0 - p[:, 1], p[:, 0]], outer, np.vstack([web_o, hub, hubi, web_i]), inner


def wheelset(M, tread="tread", n=256):
    """原点=車軸中心。回転する部分 (車輪2枚+車軸)。"""
    b = MB(); prof, outer, web, inner = wheel_section()
    for sg in (1, -1):
        f = lambda P: np.c_[P[:, 0], sg * (.680 + P[:, 1])]
        b.lathe(f(prof), M[tread], n)
        b.lathe(f(np.vstack([prof[-1:], outer])), M["rim"], n); b.lathe(f(np.vstack([outer[-1:], web, inner[:1]])), M["disc"], n // 2); b.lathe(f(np.vstack([inner, prof[:1]])), M["rim"], n)
        for k in range(2):                                # 刻印・油穴栓
            a = .7 + k * math.pi; b.cyl(.011, .004, (.372 * math.sin(a), sg * (.680 + .1235), .372 * math.cos(a)), M["steel"], "y", 12, .0008)
    ax = [(.0, -1.08), (.058, -1.08), (.060, -1.075), (.060, -.90), (.072, -.885), (.080, -.86), (.0925, -.845), (.0925, -.655), (.084, -.63), (.080, -.58), (.0800, .58), (.084, .63), (.0925, .655), (.0925, .845), (.080, .86), (.072, .885), (.060, .90), (.060, 1.075), (.058, 1.08), (0, 1.08)]
    b.lathe(ax, M["axle"], 64)
    return b.obj("wheelset")


def axleboxes(M):
    """原点=車軸中心。回転しない軸箱・ばね座・歯車箱。"""
    b = MB()
    for sg in (1, -1):
        y = lambda v: sg * v
        b.lathe([(.075, y(.885)), (.118, y(.885)), (.135, y(.90)), (.140, y(.915)), (.140, y(1.075)), (.150, y(1.08)), (.150, y(1.105)), (.146, y(1.110)), (.128, y(1.110)), (.126, y(1.125)), (.120, y(1.131)), (.0, y(1.131))], M["cast"], 56)
        b.cyl(.050, .006, (0, y(1.134), 0), M["cast"], "y", 28, .002)
        for k in range(8):
            a = (k + .5) * math.pi / 4; b.bolt((.139 * math.sin(a), y(1.112), .139 * math.cos(a)), .0095, .013 * 1, M["steel"], "y")
        for sx in (1, -1):                                # 円筒案内のばね座 (リング) と腕
            b.ring(.060, .112, .042, (sx * .240, y(.995), -.062), M["cast"], "z", 48, .005)
            b.ring(.100, .118, .070, (sx * .240, y(.995), -.050), M["cast"], "z", 48, .004)
            b.prism([(sx * .08, -.115), (sx * .150, -.095), (sx * .150, -.030), (sx * .10, .070), (sx * .06, .100), (sx * .02, .02)], .150, M["cast"], "xz", (0, y(.995), 0), .006)
        b.box((.10, .16, .05), (0, y(.995), .150), M["cast"], .010)
        b.tube([(0.02, y(1.0), .17), (.03, y(1.04), .24), (.10, y(1.09), .31), (.17, y(1.08), .36)], .0085, M["rubber"], 8)
    # 歯車箱 (片側)
    g = [(.09, .235), (.175, .235), (.262, .262), (.272, .275), (.272, .425), (.262, .438), (.175, .468), (.09, .468)]
    b.lathe(g, M["frame"], 48); b.box((.36, .19, .30), (-.24, .35, .03), M["frame"], .03); b.cyl(.13, .20, (-.40, .35, .05), M["frame"], "y", 32, .01)
    for k in range(10):
        a = k * math.pi / 5; b.bolt((.255 * math.sin(a), .441, .255 * math.cos(a)), .008, .010, M["steel"], "y")
    return b.obj("axlebox")


def coil(b, x, y, z0, z1, rm, rw, turns, mat):
    n = int(turns * 26); t = np.linspace(0, 1, n); a = t * turns * 2 * math.pi
    z = z0 + rw + (z1 - z0 - 2 * rw) * np.clip((t * (turns) - .6) / (turns - 1.2), 0, 1); b.tube(np.c_[x + rm * np.cos(a), y + rm * np.sin(a), z], rw, mat, 10)


def springs(M):
    """原点=車軸中心。軸ばね (上下に伸縮させるので別オブジェクト。z=-0.04〜+0.215)。"""
    b = MB()
    for sg in (1, -1):
        for sx in (1, -1):
            coil(b, sx * .240, sg * .995, 0.0, .255, .078, .0155, 5.2, M["spring"]); coil(b, sx * .240, sg * .995, 0.0, .255, .051, .009, 7.5, M["spring"])
    return b.obj("springs")


def bogie_frame(M):
    """原点=台車中心・レール頭頂高さ。"""
    b = MB(); F = M["frame"]
    side = [(-1.47, .775), (-1.50, .80), (-1.50, .855), (-1.46, .885), (-.86, .885), (-.62, .800), (.62, .800), (.86, .885), (1.46, .885), (1.50, .855), (1.50, .80), (1.47, .775), (1.42, .735),
            (.74, .735), (.66, .640), (.56, .520), (.44, .465), (-.44, .465), (-.56, .520), (-.66, .640), (-.74, .735), (-1.42, .735)]
    for sg in (1, -1):
        y = sg * .995
        b.prism(side, .150, F, "xz", (0, y, 0), .008)
        lip = [(-1.49, .872), (-1.49, .897), (-.855, .897), (-.615, .812), (.615, .812), (.855, .897), (1.49, .897), (1.49, .872), (.862, .872), (.62, .787), (-.62, .787), (-.862, .872)]
        b.prism(lip, .186, F, "xz", (0, y, 0), .004)      # 上フランジ
        low = [(-.75, .748), (-.67, .652), (-.57, .532), (-.445, .477), (.445, .477), (.57, .532), (.67, .652), (.75, .748), (.765, .738), (.683, .636), (.578, .512), (.45, .452), (-.45, .452), (-.578, .512), (-.683, .636), (-.765, .738)]
        b.prism(low, .186, F, "xz", (0, y, 0), .004)
        for s in (1, -1):
            for sx in (1, -1):
                x = s * WB / 2 + sx * .240
                b.lathe([(.0, .745), (.100, .745), (.112, .735), (.112, .655), (.106, .648), (.098, .648), (.098, .70)], F, 40, "z", (x, y, 0)); b.cyl(.044, .34, (x, y, .545), M["steel"], "z", 24, .004)
                b.cyl(.035, .012, (x, y, .902), M["steel"], "z", 20, .002); b.bolt((x, y, .908), .014, .016, M["steel"])
            b.box((.20, .030, .12), (s * WB / 2, sg * 1.085, .815), F, .004)
            # 踏面ブレーキ: 制輪子・頭・てこ・シリンダ
            xw = s * WB / 2; a = np.radians(np.linspace(-26, 26, 14)); sh = np.r_[[(xw - s * (R0 + .004) * math.cos(t), R0 + .02 + (R0 + .004) * math.sin(t)) for t in a], [(xw - s * (R0 + .052) * math.cos(t), R0 + .02 + (R0 + .052) * math.sin(t)) for t in a[::-1]]]
            b.prism(sh, .082, M["shoe"], "xz", (0, sg * .7475, 0), .003)
            xb = xw - s * (R0 + .085); b.box((.07, .075, .20), (xb, sg * .7475, R0 + .02), M["cast"], .010); b.box((.05, .055, .30), (xb - s * .02, sg * .7475, R0 + .20), M["cast"], .008)
            b.cyl(.085, .20, (xb - s * .15, sg * .74, R0 + .13), M["cast"], "x", 32, .010); b.cyl(.022, .14, (xb - s * .04, sg * .74, R0 + .13), M["steel"], "x", 16, .002)
        # ボルスタアンカと受け、横ダンパ、側面の配管
        b.tube([(.13, sg * 1.245, .905), (1.02, sg * 1.245, .905)], .021, M["frame"], 16)
        for x in (.13, 1.02): b.cyl(.052, .085, (x, sg * 1.245, .905), M["cast"], "y", 28, .006); b.cyl(.024, .115, (x, sg * 1.245, .905), M["steel"], "y", 18, .003)
        b.box((.13, .20, .09), (.13, sg * 1.13, .905), F, .010)
        b.tube([(-1.40, sg * 1.085, .905), (-.88, sg * 1.085, .905), (-.62, sg * 1.085, .825), (.62, sg * 1.085, .825), (.86, sg * 1.085, .905), (1.40, sg * 1.085, .905)], .010, M["steel"], 8)
        for x in (-1.2, -.45, .45, 1.2): b.box((.03, .02, .03), (x, sg * 1.083, .905 if abs(x) > .8 else .825), M["steel"], .002)
        b.lathe([(0, .955), (.20, .955), (.235, .97), (.262, 1.0), (.268, 1.035), (.25, 1.065), (.225, 1.08), (0, 1.08)], M["rubber"], 48, "z", (0, sg * .97, 0))
        b.cyl(.27, .02, (0, sg * .97, 1.09), F, "z", 40, .004)
        # 揺れ枕吊り部の補強と銘板
        b.box((.34, .012, .16), (0, sg * 1.074, .62), F, .003); b.box((.15, .006, .06), (-.02, sg * 1.082, .63), M["steel"], .001)
        for x in (-.14, .14):
            for z in (.56, .68): b.bolt((x, sg * 1.080, z), .011, .012 * 1, M["steel"], "y")
    for x in (-.30, .30): b.cyl(.085, 1.86, (x, 0, .62), F, "y", 32, .004)
    b.box((.44, 2.42, .135), (0, 0, .885), F, .016); b.box((.52, .62, .20), (0, 0, .74), F, .02); b.cyl(.16, .10, (0, 0, .99), F, "z", 36, .01)
    for s in (1, -1):                                      # 主電動機
        x = s * .53; b.cyl(.205, .60, (x, -.16 * s, .50), F, "y", 40, .02); b.box((.30, .42, .12), (x, -.16 * s, .69), F, .02)
        for k in range(7): b.box((.012, .025, .16), (x + s * .195, -.16 * s - .24 + k * .08, .50), M["dark"], .002)
        for dy in (-.09, 0., .09): b.tube([(x, -.16 * s + dy, .74), (x - s * .06, -.16 * s + dy, .86), (x - s * .02, -.16 * s + dy * 1.4, 1.0)], .014, M["rubber"], 8)
    return b.obj("bogie_frame")


class Bogie:
    """輪軸 (回転)・軸箱・軸ばね・台車枠。pose() でシミュレーションの値を世界座標へ直接入れる。"""

    def __init__(s, src, name, body=True):
        s.frame = inst(src["frame"], name + "_f"); s.ab = []; s.ws = []; s.sp = []
        for i in range(2):
            c = empty(f"{name}_c{i}"); s.ab.append(c); inst(src["box"], f"{name}_ab{i}", parent=c)
            s.ws.append(inst(src["ws"], f"{name}_ws{i}", parent=c)); s.sp.append(inst(src["spring"], f"{name}_sp{i}"))
        s.all = [s.frame, *s.sp, *s.ws, *[o for c in s.ab for o in c.children]]

    def pose(s, S, track, data=None, frame=None, spin=None, follow=.55):
        """S=前側輪軸の位置[m]。track=(off, head)。data=(a0, a1): sim の列 [s, y, zo, zi, yaw]。"""
        off, head = track; HB = .745; Z = []; Y = []
        for i in range(2):
            si = S - i * WB; y = zo = zi = yaw = 0.0
            if data is not None:
                a = data[i]; y, zo, zi, yaw = (float(np.interp(si, a[:, 0], a[:, k])) for k in (1, 2, 3, 4))
            z = (zo + zi) / 2; roll = -math.atan2(zo - zi, 2 * HB); th = float(head(si)) - yaw; c = s.ab[i]
            c.location = (si, float(off(si)) - y, R0 + z); c.rotation_euler = Euler((roll, 0, th), "XYZ"); s.ws[i].rotation_euler = (0, (si if spin is None else spin) / R0, 0)
            Z.append((z, roll)); Y.append((si, float(off(si)) - y, th))
        sc_ = S - WB / 2; zf = follow * (Z[0][0] + Z[1][0]) / 2; pitch = -follow * (Z[0][0] - Z[1][0]) / WB; rl = follow * (Z[0][1] + Z[1][1]) / 2; th = math.atan2(Y[0][1] - Y[1][1], Y[0][0] - Y[1][0])
        s.frame.location = (sc_, (Y[0][1] + Y[1][1]) / 2, zf); s.frame.rotation_euler = Euler((rl, pitch, th), "XYZ")
        for i in range(2):
            x = WB / 2 - i * WB; top = R0 - .040 + .255 + zf - pitch * x; bot = s.ab[i].location.z - .040; h = max(.16, top - bot)
            s.sp[i].location = (s.ab[i].location.x, s.ab[i].location.y, bot); s.sp[i].rotation_euler = Euler((rl, 0, Y[i][2]), "XYZ"); s.sp[i].scale = (1, 1, min(h, .275) / .255)
        if frame is not None:
            for o in (s.frame, *s.ab, *s.sp): o.keyframe_insert("location", frame=frame); o.keyframe_insert("rotation_euler", frame=frame)
            for o in s.sp: o.keyframe_insert("scale", frame=frame)
            for o in s.ws: o.keyframe_insert("rotation_euler", frame=frame)
        return zf, rl


def pose_car(car, xc, track, front=(0, 0), rear=(0, 0), frame=None):
    """車体中心 xc。前後台車の (浮き, ロール) を弱めて車体へ伝える。"""
    off, _ = track; p = [np.array([xc + s * HC, float(off(xc + s * HC)), 0.0]) for s in (1, -1)]
    d = p[0] - p[1]; c = (p[0] + p[1]) / 2; car.location = (c[0], c[1], (front[0] + rear[0]) / 2)
    car.rotation_euler = Euler(((front[1] + rear[1]) / 2, -(front[0] - rear[0]) / (2 * HC), math.atan2(d[1], d[0])), "XYZ")
    if frame is not None: car.keyframe_insert("location", frame=frame); car.keyframe_insert("rotation_euler", frame=frame)


def bogie_src(M, tread="tread", n=256):
    d = dict(ws=wheelset(M, tread, n), box=axleboxes(M), spring=springs(M), frame=bogie_frame(M))
    for o in d.values(): o.hide_render = True; o.location = (0, 0, -500)
    return d


# ---------------------------------------------------------------- 車体
YS = 1.415; ZB = .945; ZG = 3.300; ZBELT = (1.835, 1.990); ZWIN = (2.055, 2.915); DOORX = (-5.80, 0.0, 5.80); DW = 1.240; ZD = (1.150, 3.000)
WINS = [(-7.78, 1.28), (-2.90, 2.42), (2.90, 2.42), (7.78, 1.28)]


def panel(b, outer, holes, y, mat_f, reveal, mat_rev, sg):
    """y=一定の板 (穴あき)。mat_f(z) で帯の塗り分け、穴の縁に奥行き reveal の見込みを付ける。"""
    from mathutils.geometry import tessellate_polygon
    zs = [ZBELT[0], ZBELT[1]]
    # 帯の境で3段に切り分けてから三角形化する
    for (z0, z1) in ((outer[1], zs[0]), (zs[0], zs[1]), (zs[1], outer[3])):
        loops = [[Vector((outer[0], z0, 0)), Vector((outer[2], z0, 0)), Vector((outer[2], z1, 0)), Vector((outer[0], z1, 0))]]; xs = []
        for h in holes:
            if h[:, 1].min() >= z1 - 1e-6 or h[:, 1].max() <= z0 + 1e-6: continue
            if h[:, 1].min() >= z0 - 1e-9 and h[:, 1].max() <= z1 + 1e-9: loops.append([Vector((*p, 0)) for p in h])
            else: xs.append((h[:, 0].min(), h[:, 0].max(), max(z0, h[:, 1].min()), min(z1, h[:, 1].max())))
        mat = mat_f(.5 * (z0 + z1))
        if xs:                                             # ドア開口のように段をまたぐ穴は長方形として列分割
            e = [outer[0]]
            for a in sorted(xs): e += [a[0], a[1]]
            e.append(outer[2])
            for k in range(0, len(e), 2):
                sub = [[Vector((e[k], z0, 0)), Vector((e[k + 1], z0, 0)), Vector((e[k + 1], z1, 0)), Vector((e[k], z1, 0))]] + [l for l in loops[1:] if e[k] < l[0].x < e[k + 1]]
                _tri(b, sub, y, mat, tessellate_polygon)
            for a in xs:
                if a[2] > z0 + 1e-6: _tri(b, [[Vector((a[0], z0, 0)), Vector((a[1], z0, 0)), Vector((a[1], a[2], 0)), Vector((a[0], a[2], 0))]], y, mat, tessellate_polygon)
                if a[3] < z1 - 1e-6: _tri(b, [[Vector((a[0], a[3], 0)), Vector((a[1], a[3], 0)), Vector((a[1], z1, 0)), Vector((a[0], z1, 0))]], y, mat, tessellate_polygon)
        else: _tri(b, loops, y, mat, tessellate_polygon)
    for h in holes:
        k = len(h); V = np.concatenate([np.c_[h[:, 0], np.full(k, y), h[:, 1]], np.c_[h[:, 0], np.full(k, y - sg * reveal), h[:, 1]]])
        b.add(V, np.array([[i, (i + 1) % k, (i + 1) % k + k, i + k] for i in range(k)]), mat_rev)


def _tri(b, loops, y, mat, tess):
    P = [p for l in loops for p in l]; T = tess(loops)
    b.add([(p.x, y, p.y) for p in P], np.array(T), mat)


def quad(b, x0, x1, z0, z1, y, mat): return b.add([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], np.array([[0, 1, 2, 3]]), mat)


ROOF = [(YS, ZG), (1.412, 3.335), (1.395, 3.385), (1.355, 3.44), (1.29, 3.485), (1.18, 3.525), (.95, 3.570), (.60, 3.608), (.30, 3.630), (0, 3.640)]


def car_body(M, interior=True, front=False, panto=False, name="car"):
    """原点=車体中心・レール頭頂高さ。front=True なら +x 側を先頭形状にする。"""
    b = MB(); L = 8.75; xf = L - (.55 if front else 0); red, iv = M["red"], M["ivory"]
    wins = [w for w in WINS if not (front and w[0] > 7)]
    for sg in (1, -1):
        H = [rrect(w, ZWIN[1] - ZWIN[0], .085, 6, x, sum(ZWIN) / 2) for x, w in wins]; D = [rrect(DW, ZD[1] - ZD[0], .05, 4, x, sum(ZD) / 2) for x in DOORX]
        panel(b, (-L + .12, ZB, xf - .12, ZG), H + D, sg * YS, lambda z: iv if ZBELT[0] < z < ZBELT[1] else red, .035, M["black"], sg)
        for x, w in wins:                                  # 窓: 黒枠・中桟・ガラス・上段サッシ
            y = sg * (YS - .020); h = ZWIN[1] - ZWIN[0]; o = rrect(w, h, .085, 6, x, sum(ZWIN) / 2); i = rrect(w - .07, h - .07, .055, 6, x, sum(ZWIN) / 2); k = len(o)
            b.add(np.concatenate([np.c_[o[:, 0], np.full(k, y), o[:, 1]], np.c_[i[:, 0], np.full(k, y - sg * .006), i[:, 1]]]), np.array([[j, (j + 1) % k, (j + 1) % k + k, j + k] for j in range(k)]), M["black"])
            b.box((.050, .022, h - .05), (x, y, sum(ZWIN) / 2), M["black"], .003)
            for s2 in (-1, 1): b.box((w / 2 - .09, .014, .020), (x + s2 * w / 4, y - sg * .010, ZWIN[0] + h * .66), M["silver"], .002)
            quad(b, x - w / 2 + .01, x + w / 2 - .01, ZWIN[0] + .01, ZWIN[1] - .01, y - sg * .014, M["glass"])
        for x in DOORX:                                    # ドア: 両開き2枚、縦長窓、中央の戸当たりゴム
            y = sg * (YS - .038)
            for s2 in (-1, 1):
                cx = x + s2 * DW / 4; hw = rrect(.36, .86, .06, 5, cx, 2.485)
                panel(b, (cx - DW / 4 + .004, ZD[0], cx + DW / 4 - .004, ZD[1]), [hw], y, lambda z: iv if ZBELT[0] < z < ZBELT[1] else red, .018, M["black"], sg)
                quad(b, cx - .18, cx + .18, 2.055, 2.915, y - sg * .016, M["glass"])
            b.box((.020, .016, ZD[1] - ZD[0]), (x, y, sum(ZD) / 2), M["rubber"], .002); b.box((DW, .06, .03), (x, sg * (YS - .02), ZD[0] - .015), M["silver"], .004)
            b.box((DW + .10, .018, .016), (x, sg * (YS + .008), ZD[1] + .055), red, .004)
        for x in (-6.72, 6.72) if not front else (-6.72,): b.box((.135, .003, .17), (x, sg * (YS + .001), 2.80), M["sticker"], .0005); b.cyl(.045, .002, (x, sg * (YS + .003), 2.82), M["blue"], "y", 24, .0005)
        b.box((L + xf - .3, .030, .040), ((xf - L) / 2, sg * (YS + .006), ZG + .012), M["gutter"], .008); b.box((2 * L - .3, .05, .16), (0, sg * (YS - .07), ZB - .04), M["dark"], .01)
    # 屋根
    half = np.array(ROOF); prof = np.vstack([half * [1, 1], (half * [-1, 1])[::-1][1:]])
    red_n = 3; full = [(o, prof) for o in (-L + .12, L - .12 if not front else xf - .1)]
    def roofstrip(p, m): b.sweep(p, [((x, 0, 0), np.array([0, 1., 0]), np.array([0, 0, 1.])) for x, _ in full], m, closed=False, cap=False)
    roofstrip(half[:3], red); roofstrip(half[:3] * [-1, 1], red); roofstrip(prof[2:-2], M["roof"])
    for x in np.arange(-L + 1.0, L - .8, .92): b.sweep(prof[3:-3] + [0, .0035], [((x - .012, 0, 0), np.array([0, 1., 0]), np.array([0, 0, 1.])), ((x + .012, 0, 0), np.array([0, 1., 0]), np.array([0, 0, 1.]))], M["roof"], closed=False, cap=False)
    # 妻面
    for ex in ((-1,) if front else (-1, 1)):
        x = ex * L; o = np.vstack([[(YS - .10, ZB), (YS - .10, ZG)], half[1:] * [.93, 1], (half[1:] * [-.93, 1])[::-1][1:], [(-YS + .10, ZG), (-YS + .10, ZB)]]); k = len(o)
        from mathutils.geometry import tessellate_polygon
        g = rrect(.86, 1.96, .22, 6, 0, 2.13); g[:, 1] = np.where(g[:, 1] < 1.6, np.minimum(g[:, 1], 1.15), g[:, 1])
        T = tessellate_polygon([[Vector((*p, 0)) for p in o], [Vector((*p, 0)) for p in g]]); P = np.vstack([o, g]); b.add(np.c_[np.full(len(P), x), P], np.array(T), red)
        e2 = np.vstack([[(YS, ZB), (YS, ZG)], half[1:], (half[1:] * [-1, 1])[::-1][1:], [(-YS, ZG), (-YS, ZB)]]); mid = o + (e2 - o) * [.72, .72]
        for (p, xp), (q, xq) in (((o, x), (mid, x - ex * .034)), ((mid, x - ex * .034), (e2, x - ex * .12))):
            b.add(np.vstack([np.c_[np.full(k, xp), p], np.c_[np.full(k, xq), q]]), np.array([[i, i + 1, i + 1 + k, i + k] for i in range(k - 1)]), red)
        kk = len(g); g2 = (g - [0, 2.13]) * .93 + [0, 2.13]; b.add(np.vstack([np.c_[np.full(kk, x + ex * .004), g], np.c_[np.full(kk, x + ex * .03), g], np.c_[np.full(kk, x + ex * .03), g2], np.c_[np.full(kk, x - ex * .15), g2]]), np.array([[r * kk + i, r * kk + (i + 1) % kk, (r + 1) * kk + (i + 1) % kk, (r + 1) * kk + i] for r in range(3) for i in range(kk)]), M["cream"])
        for r in range(9):                                 # 貫通幌 (半分)
            s0 = 1.03 + (.035 if r % 2 else 0); gg = (g - [0, 2.13]) * [s0 + .05, s0] + [0, 2.13]
            if r: b.add(np.vstack([np.c_[np.full(kk, x + ex * (.03 + .031 * (r - 1))), prev], np.c_[np.full(kk, x + ex * (.03 + .031 * r)), gg]]), np.array([[i, (i + 1) % kk, (i + 1) % kk + kk, i + kk] for i in range(kk)]), M["rubber"])
            prev = gg
        b.box((.30, .24, .20), (x + ex * .10, 0, .86), M["cast"], .02); b.cyl(.10, .30, (x + ex * .12, 0, .86), M["cast"], "x", 24, .02)
        for y in (-.62, .62, .78): b.tube([(x + ex * .02, y, 1.02), (x + ex * .10, y, .88), (x + ex * .24, y, .74)], .018, M["rubber"], 8)
        for z in (1.4, 1.75, 2.1, 2.45, 2.8, 3.1): b.box((.04, .24, .018), (x + ex * .035, -.95, z), M["steel"], .004)
    # 冷房装置・屋上
    b.box((4.90, 1.86, .30), (0, 0, 3.80), M["ac"], .07); b.box((4.70, 1.60, .10), (0, 0, 3.985), M["ac"], .04)
    for x in (-1.65, 1.65):
        b.ring(.36, .43, .05, (x, 0, 4.045), M["ac"], "z", 48, .008); b.cyl(.355, .01, (x, 0, 4.03), M["dark"], "z", 40, .002); b.cyl(.10, .03, (x, 0, 4.045), M["ac"], "z", 24, .006)
        for k in range(12): a = k * math.pi / 6; b.box((.27, .012, .006), (x + .23 * math.cos(a), .23 * math.sin(a), 4.052), M["dark"], .001, rot("z", a))
    for sg in (1, -1):
        for k in range(26): b.box((.10, .012, .16), (-2.2 + k * .176, sg * .932, 3.80), M["dark"], .002)
    for x in (-7.6, -6.4, 6.4, 7.6): b.box((.35, .35, .09), (x, .35, 3.67), M["roof"], .02)
    if panto: pantograph(b, M, -7.0)
    # 床下: 台車の間の機器箱
    rng = np.random.default_rng(5 if not front else 9)
    for sg in (1, -1):
        x = -3.05
        while x < 2.8:
            w = float(rng.choice([.75, 1.05, 1.45, 1.9])); h = float(rng.uniform(.42, .60)); w = min(w, 3.05 - x)
            if w < .4: break
            b.box((w - .08, .62, h), (x + w / 2, sg * .98, .90 - h / 2), M["box"], .015)
            for k in range(max(1, int(w / .5))): b.box((.40, .012, h - .10), (x + .27 + k * .47, sg * 1.293, .90 - h / 2), M["box"], .006); b.box((.05, .02, .07), (x + .27 + k * .47, sg * 1.302, .90 - h * .72), M["steel"], .004)
            for dx in (.08, w - .16): b.box((.05, .55, .06), (x + dx, sg * .98, .925), M["dark"], .004)
            x += w
        for z, y in ((.93, .60), (.90, .52), (.93, .44)): b.tube([(-8.3, sg * y, z), (8.3, sg * y, z)], .016, M["steel"], 8)
    b.box((2 * L - .3, 2.6, .06), (0, 0, 1.03), M["dark"], .01)
    if interior:
        x1 = xf - .3
        b.box((L + x1, 2.70, .02), ((x1 - L) / 2, 0, 1.15), M["floor"], .002); b.box((L + x1, 2.66, .02), ((x1 - L) / 2, 0, 3.28), M["ceil"], .002)
        for sg in (1, -1):
            for x in np.arange(-7.5, x1, 1.5): b.box((1.28, .13, .02), (x, sg * .62, 3.262), M["lamp"], .003)
            for x0, x2 in ((-8.4, -6.55), (-5.05, -.75), (.75, 5.05), (6.55, 8.4)):
                if front and x2 > 8: continue
                w = x2 - x0; b.box((w, .46, .12), ((x0 + x2) / 2, sg * 1.13, 1.56), M["seat"], .03); b.box((w, .09, .44), ((x0 + x2) / 2, sg * 1.345, 1.83), M["seat"], .03)
                for x in (x0, x2): b.tube([(x, sg * .92, 1.16), (x, sg * .92, 3.24)], .016, M["silver"], 10); b.box((.03, .42, .72), (x, sg * 1.15, 1.72), M["cream"], .01)
                b.tube([(x0, sg * .95, 2.98), (x2, sg * .95, 2.98)], .015, M["silver"], 8)
                for x in np.arange(x0 + .2, x2 - .1, .32): b.box((.018, .004, .16), (x, sg * .95, 2.90), M["cream"], .001); b.lathe(np.c_[.046 + .007 * np.cos(np.linspace(0, 6.283, 7)), .007 * np.sin(np.linspace(0, 6.283, 7))], M["cream"], 18, "y", (x, sg * .95, 2.775))
    if front: cab(b, M, xf - .12)
    return b.obj(name, smooth=30, fix=False)


def cab(b, M, x0):
    """先頭部 (+x側): 上半分をわずかに傾けた前面、黒い窓回り、窓下の帯、灯具、スカート。"""
    from mathutils.geometry import tessellate_polygon
    half = np.array(ROOF); full = np.vstack([[(YS, ZB)], half, (half * [-1, 1])[::-1][1:], [(-YS, ZB)]]); k = len(full)
    fx = lambda z: x0 + .62 - .20 * np.clip((z - 2.0) / 1.6, 0, 1) ** 1.3 - .03 * np.clip((1.9 - z) / 1., 0, 1)
    rings = []
    for t, sy in ((0, 1.), (.35, .995), (.62, .985), (.82, .96), (.94, .92), (1., .86)):
        p = full.copy(); p[:, 0] *= sy; p[:, 1] = ZB + (p[:, 1] - ZB) * (1 - .035 * t ** 3); rings.append(np.c_[x0 + (fx(p[:, 1]) - x0) * t, p])
    V = np.vstack(rings); n = len(rings)
    for r in range(n - 1):
        for i in range(k - 1):
            z = V[r * k + i:r * k + i + 2, 2].mean(); b.add(V[[r * k + i, r * k + i + 1, (r + 1) * k + i + 1, (r + 1) * k + i]], np.array([[0, 1, 2, 3]]), M["roof"] if z > 3.42 and r < 3 else M["red"])
    e = rings[-1]
    def strip(z0, z1, m, off=0.0, ys=1.0):
        w = np.interp([z0, z1], e[:11, 2], e[:11, 1]) * ys; b.add([(fx(z0) + off, -w[0], z0), (fx(z0) + off, w[0], z0), (fx(z1) + off, w[1], z1), (fx(z1) + off, -w[1], z1)], np.array([[0, 1, 2, 3]]), m)
    zz = [ZB, 1.25, ZBELT[0] - .02, ZBELT[1] + .02, 2.12]
    strip(ZB, ZBELT[0] - .03, M["red"]); strip(ZBELT[0] - .03, ZBELT[1] + .03, M["ivory"], .001); strip(ZBELT[1] + .03, 2.10, M["red"])
    for z0, z1 in ((2.10, 2.5), (2.5, 2.9), (2.9, 3.12)): strip(z0, z1, M["black"], .0, .97); strip(z0, z1, M["red"], -.004)
    for z0, z1 in ((3.12, 3.35), (3.35, 3.52)): strip(z0, z1, M["red"])
    for y, w in ((.70, .92), (-.33, .95), (-1.02, .30)):
        z0, z1 = 2.18, 3.02; b.add([(fx(z0) + .006, y - w / 2, z0), (fx(z0) + .006, y + w / 2, z0), (fx(z1) + .006, y + w / 2 - .01, z1), (fx(z1) + .006, y - w / 2 + .01, z1)], np.array([[0, 1, 2, 3]]), M["glass"])
    for sg in (1, -1):
        b.box((.05, .42, .17), (fx(1.91) + .005, sg * .92, 1.912), M["black"], .02); b.box((.03, .16, .12), (fx(1.91) + .025, sg * 1.02, 1.912), M["head"], .02); b.box((.03, .16, .12), (fx(1.91) + .022, sg * .81, 1.912), M["silver"], .02)
    b.box((.08, 2.3, .52), (x0 + .52, 0, .60), M["box"], .04); b.box((.30, .30, .22), (x0 + .66, 0, .86), M["cast"], .03)


def pantograph(b, M, x):
    """下枠交差形に近い簡略形状 (上昇状態)。"""
    for sy in (1, -1):
        b.tube([(x - .55, sy * .55, 3.95), (x + .75, sy * .55, 3.95)], .025, M["steel"], 8)
        for sx in (1, -1): b.tube([(x + sx * .45, sy * .55, 3.95), (x - sx * .55, sy * .48, 4.55), (x, sy * .42, 5.05)], .017, M["steel"], 8); b.cyl(.05, .22, (x + sx * .55, sy * .55, 3.80), M["cream"], "z", 16, .01)
    for dx in (-.09, .09): b.tube([(x + dx, -.86, 4.98), (x + dx, -.62, 5.08), (x + dx, .62, 5.08), (x + dx, .86, 4.98)], .018, M["steel"], 8)
