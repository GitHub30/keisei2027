"""トンネル内 (分岐器・乗り上がり地点) の場面を組み立てる。"""
from kit_core import *
import kit_train as T, kit_track as K

RES = os.path.join(HERE, "..", "sim", "results"); TRACK = (K.off, K.head)


def data(case):
    d = np.load(os.path.join(RES, f"anim_{case}.npz")); return d["a0"], d["a1"]


def ghost(case="base"):
    """外れない台車 (1・2両目、後続) は base の値。範囲外は端の値で一定。"""
    return data(case)


def lamp(loc, power, size=1.2, col=(.86, .95, 1.0), target=None):
    x, y, z = loc; return area(loc, target or (x, y + 1.6, z - 2.2), size, power, col, size_y=.12, name="tubeL")


class Tunnel:
    def __init__(s, w, h, spp, s0=-9, s1=15, dens=880, motion=True, lamps=(-10, 20), lamp_power=55, exposure=0.0, portal=True, far=90., world=(.0025, .003, .0035), tread="tread", wheel_n=256, tunnel_kw=None, plain0=0., bal=True, nvar=2, branch=True, **kw):
        s.sc = setup(w, h, spp, motion=motion, world=world, exposure=exposure, **kw); s.MT = T.mats(); s.MK = K.mats_track(); s.MK["tube"].cycles.emission_sampling = "NONE"; s.MT["lamp"].cycles.emission_sampling = "NONE"
        s.rails = K.rails(s.MK, branch=branch, widen=0 if not branch else 2.5); K.sleepers_plain(s.MK, plain0, max(s1, 30))
        if branch: K.sleepers_switch(s.MK)
        if bal: K.ballast(s.MK, s0, s1, dens=dens, nvar=nvar, switch=branch)
        _, L = K.tunnel(s.MK, s1=far, **(tunnel_kw or {}))
        for p in L:
            if lamps[0] <= p[0] <= lamps[1]: lamp(p, lamp_power)
        if portal:                                     # 坑口の外光 (約88m先)。レール頭頂に筋状の反射をつくる
            y = float(K.offM(far)); b = MB(); b.add([(far, y - 2.5, -.5), (far, y + 7.2, -.5), (far, y + 7.2, 5.1), (far, y - 2.5, 5.1)], np.array([[0, 1, 2, 3]]), emis("sky", (.80, .90, 1.0), 14.0)); b.obj("portal", 0, fix=False)
        s.src = T.bogie_src(s.MT, tread, wheel_n)
        s.src_used = dict(s.src); s.src_used["ws"] = T.wheelset(s.MT, "tread_used", 128); s.src_used["ws"].hide_render = True; s.src_used["ws"].location = (0, 0, -500)
        s.cars = {}; s.bog = {}

    def add_bogie(s, name, used=False): s.bog[name] = T.Bogie(s.src_used if used else s.src, name); return s.bog[name]

    def rig(s, items):
        """カメラと照明を車輪の位置 S に追従させるための部品表。items=[(obj, dloc)]"""
        s.items = items

    def add_car(s, name, **kw):
        if "_car" not in s.__dict__: s._car = T.car_body(s.MT, name="car0", **kw); s.cars[name] = s._car
        else: s.cars[name] = inst(s._car, name)
        return s.cars[name]
