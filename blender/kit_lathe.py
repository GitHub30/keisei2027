"""車輪旋盤 (在姿車輪削正) の推定モデル: 回る輪軸・刃物台・切りくず。踏面は刃の位置で「削る前/削ったあと」が切り替わる。"""
from kit_core import *
import kit_train as T


def cut_material():
    """arc (断面弧長[m]) が刃の位置より外側なら削りたて、内側なら使い込んだ面。返り値 (材質, 値ノード)。"""
    m = NT("tread_cut"); a = m.attr("arc"); v = m.coord(); val = m.n("ShaderNodeValue"); val.outputs[0].default_value = .1; k = m.math("GREATER_THAN", a, val.outputs[0])
    g = m.math("SINE", m.math("MULTIPLY", a, 2 * math.pi / .0013)); fresh = m.mix(m.ramp(m.noise(v, 30, 4), .3, .7), (.72, .705, .68), (.60, .58, .555))
    f = m.ramp(m.noise(v, 10, 6, .65), .38, .68); old = m.mix(f, (.20, .165, .135), (.115, .070, .045)); run = m.math("MULTIPLY", m.ramp(a, .055, .065), m.ramp(a, .115, .100)); old = m.mix(m.math("MULTIPLY", run, .75), old, (.33, .31, .29))
    m.set(Base_Color=m.mix(k, old, fresh), Metallic=m.math("ADD", m.math("MULTIPLY", k, .55), .45), Roughness=m.mix(k, m.ramp(f, 0, 1, .42, .75), .20), Normal=m.bump(m.mix(k, m.math("MULTIPLY", m.noise(v, 90, 4), .5), g), .8, .00030)); return m.mat, val


def chip(b, M, p0, seed, n=90):
    """らせん状の切りくず1本。"""
    r = np.random.default_rng(seed); t = np.linspace(0, 1, n); turns = r.uniform(2.5, 6); rad = r.uniform(.006, .013); L = r.uniform(.05, .13); d = r.normal(size=3); d[2] = -abs(d[2]) * .4; d /= np.linalg.norm(d)
    u = np.cross(d, [0, 0, 1.]); u /= np.linalg.norm(u); w = np.cross(d, u); a = t * turns * 2 * math.pi; ax = np.outer(t * L, d) + np.outer(np.sin(t * 3) * .015, u); P = p0 + ax + rad * (np.outer(np.cos(a), u) + np.outer(np.sin(a), w)); wd = r.uniform(.0025, .0045)
    V = np.vstack([P, P + d * wd]); b.add(V, np.array([[i, i + 1, i + 1 + n, i + n] for i in range(n - 1)]), M["chip"])


def build(MT, frames, fps=30, rev=.9):
    """原点=車軸中心。右車輪 (y<0) を +x 側の刃物台で削る。"""
    mat, val = cut_material(); M = dict(MT); M["tread"] = mat
    m = NT("chip"); v = m.coord(); m.set(Base_Color=m.mix(m.ramp(m.noise(v, 25, 2), .35, .65), (.62, .55, .42), (.30, .36, .50)), Metallic=1., Roughness=.24); M["chip"] = m.mat
    M["mach"] = textured("mach", "dirty_concrete", 1.3, (.30, .34, .38), .45, 1.0, (.3, .55), .1, .08, .0006); M["insert"] = flat("insert", (.62, .44, .12), .28, 1.); M["holder"] = flat("holder", (.055, .055, .06), .35, .8); M["yellow"] = flat("yellow", (.65, .42, .02), .45)
    ws = T.wheelset(M, "tread", 384); ab = T.axleboxes(MT); prof, *_ = T.wheel_section(); arc = np.r_[0, np.cumsum(np.hypot(*np.diff(prof, axis=0).T))]
    b = MB(); b.box((.030, .012, .016), (.017, 0, -.004), M["insert"], .002); b.box((.22, .034, .034), (.135, .004, -.012), M["holder"], .004); b.bolt((.022, 0, .004), .0045, .004, M["steel"], "z"); b.box((.16, .13, .15), (.32, 0, -.02), M["mach"], .012); b.box((.30, .24, .10), (.42, 0, -.14), M["mach"], .012)
    for y in (-.045, .045): b.bolt((.26, y, .055), .010, .014, M["steel"], "z")
    tool = b.obj("tool", 30); b = MB(); [chip(b, M, np.array([.012, 0, -.010]), k) for k in range(3)]; ch = b.obj("chips_live", 60, fix=False); ch.parent = tool
    b = MB(); r = np.random.default_rng(2)
    for k in range(150): chip(b, M, np.array([R0x(r), -.745 + r.normal() * .10, -.500 + abs(r.normal()) * .025]), 100 + k, 60)
    b.box((1.7, 1.1, .05), (.5, -.75, -.555), M["mach"], .01); b.box((.10, 1.0, .55), (.98, -.75, -.30), M["mach"], .02); b.box((3.2, .14, 1.7), (.0, -1.75, -.1), M["mach"], .03); b.box((.8, .5, 1.3), (-1.0, -1.0, -.4), M["mach"], .03)
    for x in (-.36, .36): b.cyl(.13, .14, (x * 1.05, -.755, -.43 - .10), M["steel"], "y", 48, .006)
    b.box((4, 5, .05), (0, 0, -1.2), MT["dark"], .01); b.obj("bed", 30)
    N = frames; a0, a1 = .117, .040                                     # 踏面の外側からフランジの根元まで送る
    for f in range(0, N + 1, 1):
        p = f / max(1, N); a = a0 + (a1 - a0) * p; r_ = float(np.interp(a, arc, prof[:, 0])); x = float(np.interp(a, arc, prof[:, 1])); val.outputs[0].default_value = a; val.outputs[0].keyframe_insert("default_value", frame=f)
        th = math.radians(-6); key(tool, f, loc=(r_ * math.cos(th), -(.680 + x), r_ * math.sin(th))); ws.rotation_euler = (0, -2 * math.pi * rev * f / fps, 0); ws.keyframe_insert("rotation_euler", frame=f); ch.rotation_euler = (f * .55, f * .2, 0); ch.keyframe_insert("rotation_euler", frame=f)
    return ws, tool, val


def R0x(r): return .46 + r.normal() * .14
