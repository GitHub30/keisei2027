"""全カットの定義とレンダリング。
使い方: python shots.py <カット名> <幅> <高さ> <spp> <出力dir> [--frames a:b:step] [--still f1,f2] [--labels]
時間は edit/timing.json (ナレーションの実測) に従う。30fps のタイムラインを step ごとに描き、間は RIFE で補間する。"""
import argparse, zlib
from kit_core import *
import kit_train as T, kit_track as K

FPS = 30; TJ = os.path.join(HERE, "..", "edit", "timing.json")
DUR = dict(h1=2.7, h2=4.9, city=6.2, scar=5.2, flange=3.9, gauge=7.2, lathe=4.6, fresh=3.6, y2008=4.6, cutA=4.0, cutB=3.0, cutC=5.6, load=5.0, climb=5.6, end=7.0)
_tj = json.load(open(TJ)) if os.path.exists(TJ) else {}; DUR.update(_tj.get("shots", {})); SY = _tj.get("sync", {})
STEP = dict(h1=1, h2=2, city=3, scar=4, mark=5, flange=3, gauge=3, load=4, lathe=2, fresh=3, y2008=3, cutA=2, cutB=2, cutC=2, climb=2, end=3)
YG = -(K.G / 2)                                          # 右レールの軌間線 (直線部)
gy = lambda s: float(K.off(s)) + YG                      # 右レール軌間側の y
LAB = {}                                                 # ラベル名 -> 関数(frame) -> 3D点


def smooth(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)


def follow(objs, S, f, jit=(0, 0, 0)):
    """objs=[(obj, (ds, dy, z), (ds, dy, z) or None)] を車輪位置 S に合わせて置く。dy は右レール軌間線からの左向き距離。"""
    for o, d, tg in objs:
        p = Vector((S + d[0] + jit[0], gy(S + d[0]) + d[1] + jit[1], d[2] + jit[2])); o.location = p
        if tg is not None: o.rotation_mode = "QUATERNION"; q = (Vector((S + tg[0], gy(S + tg[0]) + tg[1], tg[2])) - p).to_track_quat("-Z", "Y"); o.rotation_quaternion = q; o.keyframe_insert("rotation_quaternion", frame=f)
        o.keyframe_insert("location", frame=f)


def sparks(MK, N, events, slow, seed=0, size=.0011):
    """events=[(frame, 原点, 平均速度, ばらつき, 個数, 寿命[s])]。重力つきの火花を細長い発光体で飛ばす。"""
    r = np.random.default_rng(seed); m = emis("spark", (1.0, .50, .16), 160.0); m.cycles.emission_sampling = "NONE"; b = MB(); b.lathe([(0, -.5), (1, -.2), (1, .3), (0, .5)], m, 5, "x"); src = b.obj("spk", 0, fix=False); src.hide_render = True; dt = 1 / FPS / slow
    for f0, p0, v0, sp, n, life in events:
        for _ in range(n):
            v = np.array(v0) + r.normal(size=3) * sp; v[2] = abs(v[2]); L = max(2, int(life * r.uniform(.4, 1.3) / dt)); o = inst(src, "spk"); fs = f0 + r.uniform(0, 2.5); sz = size * r.uniform(.6, 1.6); o.rotation_mode = "QUATERNION"; o.scale = (0, 0, 0); o.keyframe_insert("scale", frame=max(0, int(fs) - 1))
            for k in range(0, L + 1, max(1, L // 8)):
                t = k * dt; p = np.array(p0) + v * t + np.array([0, 0, -4.9]) * t * t; vv = v + np.array([0, 0, -9.8]) * t
                if p[2] < -.20: p[2] = -.20 + abs(p[2] + .20) * .3
                f = int(fs) + k; sc = (max(.004, np.linalg.norm(vv) * .0042) * (1 - .7 * k / L), sz, sz); o.location = p; o.rotation_quaternion = Vector(vv).to_track_quat("X", "Z"); o.scale = sc
                for c in ("location", "rotation_quaternion", "scale"): o.keyframe_insert(c, frame=f)
            o.scale = (0, 0, 0); o.keyframe_insert("scale", frame=int(fs) + L + 1)


def liftlog(D, Sf, N):
    """画面の数値表示用に、各フレームの位置[m]と車輪の浮き[mm] (シミュレーション値) を書き出す。"""
    s = [float(Sf(f)) for f in range(N + 1)]; return dict(s=[round(v, 4) for v in s], lift=[round(float(np.interp(v, D[0][:, 0], D[0][:, 2])) * 1000, 3) for v in s], post=[int(np.interp(v, D[0][:, 0], D[0][:, 5]) > .5) for v in s])


def flash(loc_f, frames, power, N):
    l = bpy.data.lights.new("flash", "POINT"); l.color = (1, .58, .25); l.shadow_soft_size = .03; o = bpy.data.objects.new("flash", l); bpy.context.scene.collection.objects.link(o); r = np.random.default_rng(1)
    for f in range(0, N + 1):
        e = power * r.uniform(.25, 1.0) if any(a <= f < b for a, b in frames) else 0.0; l.energy = e; l.keyframe_insert("energy", frame=f); o.location = loc_f(f); o.keyframe_insert("location", frame=f)
    return o


def tunnel(a, **kw):
    from scene_tunnel import Tunnel
    return Tunnel(a.w, a.h, a.spp, **{**dict(lamp_power=170, exposure=-.45), **kw})


def body4(X, S, f, zf, rl, back=True):
    """3両目 (この台車が後ろ側) と4両目の車体を置く。S=3両目後台車の前軸。"""
    c = S - T.WB / 2; T.pose_car(X.cars["c3"], c + 6.0, TR, rear=(zf, rl), frame=f)
    if back: T.pose_car(X.cars["c4"], c - 12.0, TR, front=(zf * .3, rl * .3), frame=f); X.bog["b4"].pose(S - 6.0, TR, BASE, frame=f)


TR = (K.off, K.head)
from scene_tunnel import data as simdata
BASE = simdata("base")


# ------------------------------------------------------------------ 1a: 1・2両目が通過 (固定カメラ)
def h1(a, N):
    X = tunnel(a, tread="tread_used", s0=-12, s1=6, exposure=-.35); v = 8.33; s0 = -2.0
    bg = [("a", 0), ("b", -6.), ("c", -18.), ("d", -24.)]; [X.add_bogie(n, True) for n, _ in bg]; [X.add_car(f"k{i}") for i in range(3)]
    for f in range(-1, N + 2):
        S = s0 + v * f / FPS
        for n, d in bg: X.bog[n].pose(S + d, TR, BASE, frame=f)
        for i in range(3): T.pose_car(X.cars[f"k{i}"], S - 1.05 + 6.0 - 18 * i, TR, frame=f)
    c = camera((0, 0, 0), (1, 0, 0), 27, fstop=5.6, focus=1.9); r = np.random.default_rng(2); near = lambda f: sum(math.exp(-((s0 + v * f / FPS + d - .6) / .9) ** 2) for _, d in bg)
    for f in range(0, N + 1):
        k = .0012 + .0035 * near(f); u = f / N; p = Vector((2.15 - .25 * u, gy(2.1) - 1.02, .40 - .06 * u)) + Vector(r.normal(size=3) * k); aim(c, p, (.15, gy(.15) + .10, .50), r.normal() * k * .6); c.keyframe_insert("location", frame=f); c.keyframe_insert("rotation_quaternion", frame=f)
    area((2.9, gy(0) - 1.62, 1.5), (.2, gy(0), .4), .8, 330, (1, .91, .80)); area((-1.8, gy(0) - 1.35, .6), (.2, gy(0), .2), .5, 170, (.72, .86, 1)); area((1.1, gy(0) + 1.15, .35), (.2, gy(0), .1), .45, 70, (.75, .88, 1))
    EV["pass"] = [round((.4 - s0 - d) / v, 3) for _, d in bg]


# ------------------------------------------------------------------ 1b: 3両目の車輪が登って落ちる (追走カメラ・スロー)
def h2(a, N):
    X = tunnel(a, s0=-9, s1=16); B = X.add_bogie("b3"); X.add_bogie("b4"); X.add_car("c3"); X.add_car("c4"); D = simdata("all"); S0 = -1.0; T_ = N / FPS; S1 = S0 + (7.05 - S0) * T_ / (SY.get('h2_end', 2.35) + .25); slow = (8.33 * T_) / (S1 - S0)
    c = camera((0, 0, 0), (1, 0, 0), 42, fstop=5.6, focus=1.4); L = [area((0, 0, 0), (1, 0, 0), .7, 260, (1, .90, .78)), area((0, 0, 0), (1, 0, 0), .5, 150, (.72, .86, 1)), area((0, 0, 0), (1, 0, 0), .45, 110, (.75, .88, 1))]
    rig = [(L[0], (2.2, -1.70, 1.0), (0, 0, .25)), (L[1], (-1.6, -1.3, .55), (.1, 0, .15)), (L[2], (.9, 1.15, .55), (0, .05, .1))]; r = np.random.default_rng(5); Sf = lambda f: S0 + (S1 - S0) * f / N
    for f in range(-1, N + 2):
        S = Sf(f); zf, rl = B.pose(S, TR, D, frame=f); body4(X, S, f, zf, rl); p = smooth((S + .6) / 3.2); q = smooth((S - 4.6) / 1.8); hit = math.exp(-max(0, S - 7.05) * 2.2) if S > 7.05 else 0
        cd = (1.75 - .42 * p + .25 * q, -.45 + .16 * p - .32 * q, .20 - .055 * p + .10 * q); tg = (.25 - .10 * p, -.01 + .02 * p - .12 * q, .20 - .075 * p + .03 * q); j = r.normal(size=3) * (.0010 + .013 * hit)
        follow([(c, cd, tg)], S, f, j); follow(rig, S, f); c.data.dof.focus_distance = 1.42 - .33 * p + .35 * q; c.data.dof.keyframe_insert("focus_distance", frame=f)
    ff = lambda S: int(round((S - S0) / (S1 - S0) * N)); ev = []
    yz = lambda S, dz=0.: (S, gy(S) - np.interp(S, D[0][:, 0], D[0][:, 1]) + .012, dz)
    for S in np.arange(2.4, 6.3, .22): ev.append((ff(S), yz(S, .002), (7.0, -.5, 1.0), 1.1, 5, .05))
    for S, n in ((7.02, 46), (7.12, 40), (7.25, 36), (7.4, 30), (7.55, 24), (7.7, 20)): ev.append((ff(S), (S, gy(S) - .15, -.155), (6.0, -1.6, 2.0), 1.9, n, .11))
    sparks(X.MK, N, ev, slow); flash(lambda f: (Sf(f) + .05, gy(Sf(f)) - .30, -.10), [(ff(7.0), N + 1)], 60, N)
    EV.update(S0=S0, S1=S1, slow=slow, contact=ff(7.05), **liftlog(D, Sf, N)); LAB["wheel"] = lambda f: [(Sf(f), gy(Sf(f)) - np.interp(Sf(f), D[0][:, 0], D[0][:, 1]) - .03, np.interp(Sf(f), D[0][:, 0], D[0][:, 2])), (Sf(f), gy(Sf(f)) - .03, 0)]


# ------------------------------------------------------------------ 2: 空撮
def city(a, N, end=False):
    import kit_city as C
    sc = setup(a.w, a.h, a.spp, bounces=3); M = C.mats_city(); MT = T.mats(); C.ground(M); C.plain_buildings(M); C.tex_buildings(); C.line(M); C.sun(); C.sky(); derailed_train(C, MT, S_FRONT)
    if end: C.ballast_near(K.mats_track(), S_FRONT - 90, S_FRONT - 38)
    c = camera((0, 0, 0), (1, 0, 0), 26)
    if not end:                                          # スカイツリー → 停まった電車へ降りる
        A = [np.array(v, float) for v in (C.P3(790, -52, 74), C.P3(752, -38, 44), C.P3(716, -21, 17))]; Bt = [np.array(v, float) for v in ((-330, -230, 190), (-170, -110, 110), C.P3(664, -1, 1.5))]; ln = (25, 27, 33)
        for f in range(-1, N + 2):
            t = smooth(f / N * 1.04); w = ((1 - t) ** 2, 2 * t * (1 - t), t * t); p = sum(k * v for k, v in zip(w, A)); q = sum(k * v for k, v in zip(w, Bt)); aim(c, p, q); c.data.lens = sum(k * v for k, v in zip(w, ln)); c.data.keyframe_insert("lens", frame=f); c.keyframe_insert("location", frame=f); c.keyframe_insert("rotation_quaternion", frame=f)
        LAB.update(skytree=lambda f: [(-520, -377, 470)], station=lambda f: [tuple(C.P3(0, 0, 8))], mark=lambda f: [tuple(C.P3(171, 0, 6))], stop=lambda f: [tuple(C.P3(S_FRONT - 45, 0, 4.2))], front=lambda f: [tuple(C.P3(S_FRONT, 0, 4.2))])
    else:                                                # 外れた台車の接写 → 引いてスカイツリー
        j = S_FRONT - 54.0                               # 3・4両目の連結面
        for f in range(-1, N + 2):
            t = smooth(f / N); p = C.P3(j + 7.5 + 8.5 * t, -5.2 - 1.4 * t, 1.25 + 2.3 * t); q = np.array(C.P3(j - .6 - 10 * t, -1.0 + .6 * t, .75 + 5.5 * t)); aim(c, p, q); c.data.lens = 40 - 12 * t; c.data.keyframe_insert("lens", frame=f); c.keyframe_insert("location", frame=f); c.keyframe_insert("rotation_quaternion", frame=f)
        c.data.dof.use_dof = False
        LAB.update(car3=lambda f: [tuple(C.P3(j + 4, -1.45, 2.6))], car4=lambda f: [tuple(C.P3(j - 4, -1.45, 2.6))], wheel=lambda f: [tuple(C.P3(j - 1.95, -1.05, .3))])


S_FRONT = 171 + 500 + 51.0                               # 3両目後台車が跡の地点から約500m進んで停止した位置


def derailed_train(C, MT, SF, n=8):
    """停止した8両。3両目後台車と4両目前台車が右へ外れ、車体が傾いている (推定)。"""
    mid = T.car_body(MT, interior=True, name="mid"); hc = T.car_body(MT, interior=True, front=True, name="hd"); src = T.bogie_src(MT, n=96); mid.hide_render = hc.hide_render = True
    lat = {(2, 1): (-.30, -.135, 1.2), (3, 0): (-.34, -.135, 1.2)}
    for i in range(n):
        x = SF - 9 - 18 * i; h = hc if i in (0, n - 1) else mid; o = inst(h, f"car{i}"); C.place(o, x, half=6.0); yf = lat.get((i, 0), (0, 0, 0)); yr = lat.get((i, 1), (0, 0, 0))
        if i == n - 1: o.rotation_euler[2] += math.pi; o.rotation_euler[1] *= -1
        if any(yf) or any(yr):
            a_, b_ = C.P3(x + 6, yf[0], yf[1]), C.P3(x - 6, yr[0], yr[1]); d = a_ - b_; o.location = (a_ + b_) / 2; o.rotation_euler = (math.radians(1.7), -math.asin(d[2] / np.linalg.norm(d)), math.atan2(d[1], d[0]))
        if 0 < i < n - 1 or True:
            for k, s in enumerate((6, -6)):
                y, z, tw = lat.get((i, k), (0, 0, 0)); f = inst(src["frame"], "f"); C.place(f, x + s, y=y, z=z * .8, tilt=(math.radians(tw), 0, math.radians(1.4) if y else 0))
                for e in (1.05, -1.05):
                    for nm in ("box", "ws", "spring"): q = inst(src[nm], nm); C.place(q, x + s + e, y=y - (.02 * e if y else 0), z=.43 + z - (.04 if nm == "spring" else 0), tilt=(math.radians(tw * .4), 0, math.radians(1.4) if y else 0))


def end(a, N): city(a, N, True)


# ------------------------------------------------------------------ 3: レールに残った跡
def scar(a, N):
    X = tunnel(a, s0=-4, s1=16, motion=False, exposure=-.30); K.scar(X.MK); g = lambda s: float(K.offM(s)) + YG
    c = camera((0, 0, 0), (1, 0, 0), 35, fstop=8, focus=.7)
    u0 = (SY.get("scar_dim", 3.2) - 1.7) / (N / FPS); u1 = (SY.get("scar_dim", 3.2) + .25) / (N / FPS)
    for f in range(0, N + 1):
        x = f / N; t = smooth((x - u0) / (u1 - u0)); v = min(1, x / u0); s = .50 + .12 * v - 1.72 * t - .05 * max(0, x - u1); p = (s, g(s) + .10 + .12 * t, .20 + .36 * t); q = (1.42 - .62 * t + .06 * v, g(1.2) - .012 + .03 * t, -.03); aim(c, p, q); c.keyframe_insert("location", frame=f); c.keyframe_insert("rotation_quaternion", frame=f); c.data.dof.focus_distance = (Vector(q) - Vector(p)).length * (1.0 - .04 * t); c.data.dof.keyframe_insert("focus_distance", frame=f)
    area((1.6, g(1) - 1.3, .75), (.9, g(1), 0), .5, 95, (1, .92, .82)); area((3.4, g(3) + .9, .7), (.9, g(1), 0), .6, 90, (.75, .88, 1)); area((-.8, g(0) - .9, .8), (.1, g(0), 0), .5, 45, (1, .95, .9))
    LAB.update(tip=lambda f: [(0, g(0) + .004, .001)], mark=lambda f: [(1.0, g(1.0) - .004, .001)], dim=lambda f: [(s, g(s) + .075, -.0) for s in np.linspace(0, 1, 9)])


def mark(a, N):
    X = tunnel(a, s0=-4, s1=12, motion=False, exposure=-.25); K.scar(X.MK); g = lambda s: float(K.offM(s)) + YG; c = camera((0, 0, 0), (1, 0, 0), 33, fstop=11, focus=1.6)
    for f in range(0, N + 1):
        t = f / N; p = (-1.15 + .10 * t, g(0) + .42, 1.02 - .03 * t); q = (1.55 + .05 * t, g(1.5) - .02, -.05); aim(c, p, q); c.keyframe_insert("location", frame=f); c.keyframe_insert("rotation_quaternion", frame=f); c.data.dof.focus_distance = 2.2; c.data.dof.keyframe_insert("focus_distance", frame=f)
    area((1.6, g(1) - 1.3, .9), (1.2, g(1), 0), .6, 120, (1, .92, .82)); area((4.2, g(3) + .9, .8), (1.4, g(1), 0), .6, 110, (.75, .88, 1)); area((-.9, g(0) - .9, 1.0), (.3, g(0), 0), .5, 60, (1, .95, .9))
    LAB.update({f"m{k}": (lambda f, k=k: [(k, g(k) + .004, .001), (k, g(k) + .10, 0)]) for k in range(0, 5)}); LAB.update(real=lambda f: [(1.0, g(1.0) - .02, .001)], band=lambda f: [(s, g(s) - .03, .001) for s in np.linspace(1.39, 2.74, 12)], edge=lambda f: [(s, g(s) + .012, .001) for s in np.linspace(0, 4, 21)])


# ------------------------------------------------------------------ 4: フランジ
def flange(a, N):
    X = tunnel(a, s0=-13, s1=1, branch=False, plain0=-24., exposure=-.30); B = X.add_bogie("b"); X.add_car("c3"); D = BASE; c = camera((0, 0, 0), (1, 0, 0), 58, fstop=9, focus=.8); L = [area((0, 0, 0), (1, 0, 0), .5, 60, (1, .92, .82)), area((0, 0, 0), (1, 0, 0), .4, 45, (.75, .88, 1)), area((0, 0, 0), (1, 0, 0), .4, 60, (1, .95, .9))]
    for f in range(-1, N + 2):
        S = -8.0 + 2.6 * f / N; zf, rl = B.pose(S, TR, D, frame=f); T.pose_car(X.cars["c3"], S - 1.05 + 6, TR, frame=f); t = smooth(f / N); follow([(c, (.95 - .22 * t, .155 - .025 * t, .070 - .012 * t), (.03, -.004, .052 - .030 * t))], S, f); follow([(L[0], (1.3, .95, .8), (0, 0, .1)), (L[1], (-.7, .9, .35), (0, .03, 0)), (L[2], (1.2, -.9, .5), (0, -.05, .1))], S, f)
        c.data.dof.focus_distance = .88 - .22 * t; c.data.dof.keyframe_insert("focus_distance", frame=f)
    Sf = lambda f: -8.0 + 2.6 * f / N; LAB.update(h=lambda f: [(Sf(f), gy(Sf(f)) + .020, .0), (Sf(f), gy(Sf(f)) + .020, -.028)], fl=lambda f: [(Sf(f) + .10, gy(Sf(f)) + .012, -.010)], rail=lambda f: [(Sf(f) + .20, gy(Sf(f) + .20) - .03, 0)])


# ------------------------------------------------------------------ 5: 線路の幅 / 9: 重さの抜け (輪軸を正面から)
def gauge(a, N, load=False):
    X = tunnel(a, s0=-13, s1=1, branch=False, plain0=-24., exposure=-.35, motion=load); S = -6.0; b0 = float(K.off(S)); ws = inst(X.src["ws"], "W"); bx = inst(X.src["box"], "Bx"); rr = X.rails[0]; dl = (.0095 / 2, .082)
    c = camera((S + 4.4, b0, .62), (S, b0, .37), 36, fstop=9, focus=4.2); D = simdata("all"); T_ = N / FPS; tm = SY.get('gauge_mm', 2.4) / T_; t0 = SY.get('gauge_de', 3.6) / T_ + .03; t1 = SY.get('gauge_cm', 5.4) / T_ + .01; lw = SY.get('load_half', 4.6) / T_
    for f in range(-1, N + 2):
        t = f / N; v_ = smooth(t)
        if load: aim(c, (S + 2.46 - .14 * v_, b0 - .20 - .10 * v_, .37 - .08 * v_), (S, b0 - .635, .472)); c.data.dof.focus_distance = 2.42 - .13 * v_; c.data.dof.keyframe_insert("focus_distance", frame=f)
        else: aim(c, (S + 4.4 - .35 * v_, b0 + .25 - .25 * v_, .50 - .06 * t), (S, b0, .24))
        c.keyframe_insert("location", frame=f); c.keyframe_insert("rotation_quaternion", frame=f)
        if not load:
            w = .0095 * smooth((t - tm + .02) / .08) + (.088 - .0095) * smooth((t - t0) / (t1 - t0)); rr.location.y = -w; rr.keyframe_insert("location", frame=f)
            fall = np.clip((t - t1 + .012) / .055, 0, 1) ** 2; bounce = .012 * abs(math.sin((t - t1 - .043) * 60)) * math.exp(-(t - t1) * 28) if t > t1 + .043 else 0; dz = -.136 * fall + bounce; y = -.012 * smooth((t - .3) / .2)
            zo, zi = dz, 0.0; ws.rotation_euler = (-math.atan2(zo - zi, 1.49), math.radians(20), 0)
        else:
            u = smooth((t - lw - .02) / (.96 - lw)); zo = .0285 * u; zi = 0.; y = -.0075 - .012 * u; ws.rotation_euler = (-math.atan2(zo, 1.49), .35 + t * .9, -.010 * u)
        ws.location = (S, b0 + y, T.R0 + (zo + zi) / 2); bx.location = ws.location; bx.rotation_euler = (ws.rotation_euler[0], 0, ws.rotation_euler[2])
        for o in (ws, bx): o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_euler", frame=f)
    if load: c.data.lens = 34; c.data.dof.aperture_fstop = 7
    area((S + 3.2, b0 - 1.7, 1.7), (S, b0, .3), .9, 230, (1, .92, .82)); area((S + 3.0, b0 + 1.9, 1.3), (S, b0, .3), .9, 170, (.78, .89, 1)); area((S - 2.2, b0, 1.9), (S, b0, .5), 1.4, 260, (.75, .88, 1)); area((S + 1.4, b0, .9), (S + .3, b0, 0), .9, 40)
    G2 = K.G / 2; EV.update(t0=t0, t1=t1, tm=tm, lw=lw, W=[.0095, .088])
    def lift(f):
        u = smooth((f / N - lw - .02) / (.96 - lw)); return .0285 * u if load else 0
    LAB.update(L=lambda f: [(S + .45, b0 + G2, 0)], R=lambda f: [(S + .45, b0 - G2, 0)], R2=lambda f: [(S + .45, b0 - G2 + rr_y(rr, f), 0)], wR=lambda f: [(S, b0 - .7450, .43 + lift(f)), (S, b0 - .745, .0 + lift(f)), (S, b0 - .745, .92)], wL=lambda f: [(S, b0 + .7450, .43), (S, b0 + .745, 0), (S, b0 + .745, .92)])


def rr_y(o, f):
    bpy.context.scene.frame_set(int(f)); return o.location.y


def load(a, N): gauge(a, N, True)


# ------------------------------------------------------------------ 6: 車輪を削る
def lathe(a, N, fresh=False):
    import kit_lathe as KL
    sc = setup(a.w, a.h, a.spp, exposure=.15); MT = T.mats(); hdri("machine_shop_02.hdr", .55 if not fresh else .30, rotz=2.2, sat=.30)
    ws, tool, val = KL.build(MT, N if not fresh else N, rev=.8 if not fresh else .22)
    c = camera((1, 0, 0), (0, 0, 0), 60, fstop=7, focus=.8)
    for f in range(0, N + 1):
        t = smooth(f / N)
        if fresh: val.outputs[0].default_value = .0; val.outputs[0].keyframe_insert("default_value", frame=f); tool.location = (3, 0, -3); tool.keyframe_insert("location", frame=f); p = (.735 - .050 * t, -1.015 + .085 * t, .165 - .055 * t); q = (.412, -.728 + .004 * t, .018)
        else: p = (.98 - .10 * t, -1.18 + .10 * t, .30 - .06 * t); q = (.43, -.752, -.045)
        aim(c, p, q); c.keyframe_insert("location", frame=f); c.keyframe_insert("rotation_quaternion", frame=f); c.data.dof.focus_distance = (Vector(p) - Vector(q)).length * .97; c.data.dof.keyframe_insert("focus_distance", frame=f)
    if fresh: area((.52, -1.20, -.02), (.43, -.75, .0), .10, 5.5, (1, .94, .86)); area((.56, -.34, .06), (.43, -.72, .02), .10, 5.0, (.72, .86, 1)); area((1.0, -.62, -.35), (.42, -.72, .0), .12, 1.6, (1, .95, .9))
    else: area((1.1, -.2, .9), (.42, -.75, 0), .35, 42, (1, .95, .88)); area((.9, -1.7, .1), (.42, -.75, 0), .5, 30, (.75, .87, 1)); area((.55, -.75, 1.2), (.40, -.75, .1), .25, 18)
    if not fresh:
        ev = []; r = np.random.default_rng(3)
        for f in range(0, N, 3): ev.append((f, tuple(tool_at(tool, f) + np.array([.006, 0, -.006])), (.7, -.15, -.4), .8, 2, .10))
        sparks(None, N, ev, 1.6, size=.0007)
    LAB.update(tool=lambda f: [tuple(tool_at(tool, f))], tread=lambda f: [(.43, -.745, .02)])


def tool_at(o, f): bpy.context.scene.frame_set(int(f)); return np.array(o.location)


def fresh(a, N): lathe(a, N, True)


# ------------------------------------------------------------------ 7: 2008年の例 (屋外の分岐器)
def y2008(a, N):
    sc = setup(a.w, a.h, a.spp, exposure=.25); hdri("kloofendal_48d_partly_cloudy_puresky.hdr", .75, rotz=.6); MT = T.mats(); MK = K.mats_track(); K.rails(MK); K.sleepers_plain(MK, 0, 30); K.sleepers_switch(MK); K.ballast(MK, -10, 12, nvar=2); src = T.bogie_src(MT); B = T.Bogie(src, "b"); D = simdata("all"); st = flat("stainless", (.62, .62, .61), .33, 1.0); b = MB(); b.box((19.6, 2.95, 2.55), (5.8, 0, 2.38), st, .05); [b.box((19.62, .006, .018), (5.8, sg * 1.478, z), st, .002) for sg in (1, -1) for z in np.arange(1.25, 1.75, .055)]; b.box((19.0, 2.5, .16), (5.8, 0, 1.03), MT["dark"], .01); body = b.obj("stbody", 30); sun_ = bpy.data.lights.new("sun", "SUN"); sun_.energy = 5.0; sun_.color = (1, .92, .80); sun_.angle = .009; so = bpy.data.objects.new("sun", sun_); bpy.context.scene.collection.objects.link(so); so.rotation_euler = (math.radians(69), 0, math.radians(32))
    c = camera((0, 0, 0), (1, 0, 0), 34, fstop=8, focus=1.8)
    for f in range(-1, N + 2):
        S = -3.4 + 7.0 * f / N; zf, rl = B.pose(S, TR, D, frame=f); body.location = (S - 1.05, float(K.off(S - 1.05)), zf); body.rotation_euler = (rl * .5, 0, float(K.head(S - 1.05))); body.keyframe_insert('location', frame=f); body.keyframe_insert('rotation_euler', frame=f); t = smooth(f / N); p = (S + 1.75, gy(S) - .95 - .1 * t, .62 - .22 * t); q = (S + .02, gy(S) + .06, .26); aim(c, p, q); c.keyframe_insert("location", frame=f); c.keyframe_insert("rotation_quaternion", frame=f)
    LAB["tip"] = lambda f: [(0, gy(0), 0)]


# ------------------------------------------------------------------ 8: 断面カットモデル (幅だけ / 摩擦だけ / 重なったとき)
def cut_(a, N, case, S0, S1, widen, width=.205, cz=.004, hold=0.0, chase=False, dx=0.0):
    """進行方向の正面から見た車輪とレールの断面。位置はシミュレーションの値そのまま (ヨーは省略)。"""
    from mathutils.geometry import tessellate_polygon
    sc = setup(a.w, a.h, a.spp, bounces=3, exposure=.05, world=(.010, .012, .016)); MT = T.mats(); D = simdata(case)
    m = NT("sec_w"); v = m.coord("Object"); m.set(Base_Color=m.mix(m.ramp(m.noise(v, 60, 4), .3, .7), (.78, .30, .030), (.62, .22, .022)), Roughness=.48, Normal=m.bump(m.noise(v, 300, 3), .15, .0003)); cw = m.mat
    m = NT("sec_r"); v = m.coord("Object"); m.set(Base_Color=m.mix(m.ramp(m.noise(v, 60, 4), .3, .7), (.33, .40, .47), (.25, .31, .37)), Roughness=.48, Normal=m.bump(m.noise(v, 300, 3), .15, .0003)); cr = m.mat
    st = NT("cutsteel"); v = st.coord("Object"); n = st.noise(v, 40, 4, .6, (.05, 1, 1)); st.set(Base_Color=st.mix(n, (.60, .59, .57), (.44, .43, .41)), Metallic=1.0, Roughness=st.ramp(n, .3, .7, .22, .34)); steel = st.mat
    def cap(b, P, mat):                                   # P=(y,z) の閉じた輪郭を x=0 の面に貼る
        tri = tessellate_polygon([[Vector((y, z, 0)) for y, z in P]]); V = [(0, y, z) for y, z in P]; F = []
        for i, j, k in tri: A = np.cross(np.array(V[j]) - V[i], np.array(V[k]) - V[i])[0]; F.append((i, j, k) if A > 0 else (i, k, j))
        b.add(V, np.array(F), mat)
    prof, outer, web, inner = T.wheel_section(); b = MB(); full = np.vstack([prof, outer, web, inner]); keep = [0]
    for i in range(1, len(full)):
        if np.hypot(*(full[i] - full[keep[-1]])) > 2e-5: keep.append(i)
    full = full[keep]; b.lathe(np.c_[full[:, 0], -(.680 + full[:, 1])], steel, 160, "y", closed=True, a0=math.pi, a1=2 * math.pi); cap(b, [(-(.680 + q), -r) for r, q in full], cw); wh = b.obj("cutwheel", 35, fix=False)
    sec = K.rail_section(16); P = [(-u, z) for u, z in sec[:, :2]]; b = MB(); n_ = len(P); X_ = [-.9, 0.]; V = [(x, y, z) for x in X_ for y, z in P]; b.add(V, np.array([[i, (i + 1) % n_, n_ + (i + 1) % n_, n_ + i] for i in range(n_)]), steel); cap(b, P, cr); rl_ = b.obj("cutrail", 35, fix=False)
    gl = lambda s: -(K.G / 2 + float(K.gw(s, widen)) / 2); y0 = -(K.G / 2 + .0025); c = camera((1.15, y0 + .07 + dx, .085), (0, y0 - .012 + dx, cz), 50, fstop=11, focus=1.15); c.data.sensor_fit = "HORIZONTAL"; c.data.sensor_width = 36; dist = (Vector((1.15, y0 + .07, .085)) - Vector((0, y0 - .012, cz))).length; c.data.lens = 36 * dist / width
    def SS(f): u = np.clip(f / N / (1 - hold), 0, 1); return S0 + (S1 - S0) * u
    def state(s): i = D[0]; return [float(np.interp(s, i[:, 0], i[:, k])) for k in (1, 2, 3)]
    for f in range(-1, N + 2):
        s = SS(f)
        if chase: q = smooth((s - 5.0) / 2.2); aim(c, (1.15, y0 + .07 - .05 * q, .085 + .03 * q), (0, y0 - .012 - .075 * q, cz - .015 * q)); c.data.lens = 36 * dist / (width + .17 * q); c.data.keyframe_insert('lens', frame=f); c.keyframe_insert('location', frame=f); c.keyframe_insert('rotation_quaternion', frame=f)
        y, zo, zi = state(s); wh.location = (0, -y, T.R0 + (zo + zi) / 2); wh.rotation_euler = (-math.atan2(zo - zi, 1.49), 0, 0); wh.keyframe_insert("location", frame=f); wh.keyframe_insert("rotation_euler", frame=f); rl_.location = (0, gl(s), 0); rl_.keyframe_insert("location", frame=f)
    bd = flat("backdrop", (.018, .021, .027), .8); b = MB(); b.box((.02, 4, 3), (-1.6, y0, .3), bd, 0); b.obj("bd", 0, fix=False)
    area((.9, y0 + .75, .75), (0, y0, .02), .5, 17, (1, .95, .88)); area((.9, y0 - .85, .45), (0, y0, .02), .5, 10, (.75, .87, 1)); area((-.7, y0 - .3, .55), (-.2, y0, .0), .5, 16, (.80, .90, 1)); area((-.6, y0 + .45, .12), (-.2, y0, .0), .3, 8, (1, .85, .7))
    tipy = float(prof[prof[:, 0].argmax(), 1])
    def tip(f): s = SS(f); y, zo, zi = state(s); return (0, -y - .680 - tipy, -.028 + zo)
    EV.update(S0=S0, S1=S1, case=case, hold=hold, s=[round(float(SS(f)), 4) for f in range(N + 1)], lift=[round(state(SS(f))[1] * 1000, 3) for f in range(N + 1)], widen=widen); LAB.update(tip=lambda f: [tip(f)], top=lambda f: [(0, gl(SS(f)) - .012, 0)], ruler=lambda f: [(0, y0 + .052, z / 1000) for z in (-30, -20, -10, 0, 10, 20, 30, 40)])


def cutA(a, N): cut_(a, N, "wide", -1.2, 3.6, 9.5, dx=.013)
def cutB(a, N): cut_(a, N, "friction", -1.2, 3.0, 2.5, dx=.013)
def cutC(a, N): cut_(a, N, "all", -.9, climb_end(N), 2.5, width=.225, cz=.012, chase=True)


def climb_end(N): return -.9 + 7.95 * (N / FPS) / (SY.get("climb_over", 2.9) + .30)            # 「乗り越えた」の途中で落ちる


# ------------------------------------------------------------------ 10: 条件が重なって乗り越える (軌間側の低いカメラ)
def climb(a, N):
    X = tunnel(a, s0=-9, s1=16, exposure=-.30); B = X.add_bogie("b3"); X.add_bogie("b4"); X.add_car("c3"); X.add_car("c4"); D = simdata("all"); S0, S1 = -.9, climb_end(N); Sf = lambda f: S0 + (S1 - S0) * f / N; slow = 8.33 * N / FPS / (S1 - S0)
    c = camera((0, 0, 0), (1, 0, 0), 56, fstop=8, focus=.9); c.data.shift_y = -.20; L = [area((0, 0, 0), (1, 0, 0), .5, 95, (1, .92, .82)), area((0, 0, 0), (1, 0, 0), .45, 90, (.72, .86, 1)), area((0, 0, 0), (1, 0, 0), .5, 170, (1, .90, .78))]; r = np.random.default_rng(8)
    for f in range(-1, N + 2):
        S = Sf(f); zf, rl = B.pose(S, TR, D, frame=f); body4(X, S, f, zf, rl); q = smooth((S - 4.4) / 2.2); hit = math.exp(-max(0, S - 7.05) * 2.2) if S > 7.05 else 0
        follow([(c, (.98 + .25 * q, .30 + .16 * q, .115 + .09 * q), (.02, -.02 - .07 * q, .045))], S, f, r.normal(size=3) * (.0007 + .011 * hit)); follow([(L[0], (1.4, 1.05, .8), (0, 0, .1)), (L[1], (-.9, 1.0, .35), (0, 0, 0)), (L[2], (1.6, -1.3, .7), (0, -.05, .1))], S, f); c.data.dof.focus_distance = 1.0 + .3 * q; c.data.dof.keyframe_insert("focus_distance", frame=f)
    ff = lambda S: int(round((S - S0) / (S1 - S0) * N)); ev = [(ff(S), (S, gy(S) - np.interp(S, D[0][:, 0], D[0][:, 1]) + .012, .002), (7, .3, 1.0), 1.0, 5, .05) for S in np.arange(2.4, 6.3, .25)] + [(ff(S), (S, gy(S) - .15, -.15), (6, .6, 2.2), 1.9, n, .11) for S, n in ((7.02, 40), (7.15, 36), (7.3, 30), (7.45, 24))]
    sparks(X.MK, N, ev, slow, 3); flash(lambda f: (Sf(f) + .05, gy(Sf(f)) - .25, -.08), [(ff(7.0), N + 1)], 60, N); EV.update(S0=S0, S1=S1, slow=slow, contact=ff(7.05), **liftlog(D, Sf, N)); LAB["gap"] = lambda f: [(Sf(f), gy(Sf(f)) - .02, 0), (Sf(f), gy(Sf(f)) - .02, np.interp(Sf(f), D[0][:, 0], D[0][:, 2]))]


EV = {}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("shot"); ap.add_argument("w", type=int); ap.add_argument("h", type=int); ap.add_argument("spp", type=int); ap.add_argument("out"); ap.add_argument("--frames"); ap.add_argument("--still"); ap.add_argument("--labels", action="store_true"); ap.add_argument("--noblur", action="store_true")
    a = ap.parse_args(); N = int(round(DUR[a.shot] * FPS)); import time; t = time.time(); globals()[a.shot](a, N); linearize(); sc = bpy.context.scene; sc.frame_start = 0; sc.frame_end = N; os.makedirs(a.out, exist_ok=True)
    if a.noblur: sc.render.use_motion_blur = False
    print(f"[{a.shot}] N={N} build {time.time() - t:.1f}s", flush=True)
    if a.still: F = [int(float(x) * N) if "." in x else int(x) for x in a.still.split(",")]
    elif a.frames: s = [int(x) if x else None for x in a.frames.split(":")]; F = list(range(s[0] or 0, (s[1] if s[1] is not None else N) + 1, s[2] if len(s) > 2 and s[2] else STEP[a.shot]))
    else: F = list(range(0, N + 1, STEP[a.shot])); F += [] if F[-1] == N else [N]
    if a.labels:
        out = {k: [] for k in LAB}
        for f in range(0, N + 1): pts = {k: v(f) for k, v in LAB.items()}; sc.frame_set(f); [out[k].append(project(p)) for k, p in pts.items()]
        json.dump(dict(N=N, w=a.w, h=a.h, ev=EV, lab=out), open(os.path.join(a.out, "labels.json"), "w"), default=float); print("labels", list(out)); sys.exit()
    json.dump(EV, open(os.path.join(a.out, "ev.json"), "w"), default=float)
    for f in F:
        p = os.path.join(a.out, f"{f:04d}.png")
        if os.path.exists(p) and not a.still: continue
        t = time.time(); sc.cycles.seed = zlib.crc32(b"%d" % f) % 100000; render(p, f); print(f"{a.shot} {f}/{N} {time.time() - t:.1f}s", flush=True)
