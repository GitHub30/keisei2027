"""3Dモデルの寸法検査: 実際に作ったメッシュの頂点を測り、設計値 (sim/profiles.py) と mm 単位で比べる。
使い方: python check_dims.py"""
from kit_core import *
import kit_train as T, kit_track as K, profiles as P

setup(64, 64, 1); MT = T.mats(); MK = K.mats_track(); rows = []
co = lambda o: np.array([v.co for v in o.data.vertices], float) * 1000.0             # [mm]


def add(name, got, want): rows.append((name, got, want)); print(f"{name:<34}{got:>11.3f}{want:>11.3f}{got - want:>+9.3f} mm")


print(f"{'部位':<30}{'モデル':>10}{'設計値':>9}{'差':>8}")
V = co(T.wheelset(MT, "tread", 384)); r = np.hypot(V[:, 0], V[:, 2])
for sg, nm in ((1, "左"), (-1, "右")):
    y = sg * V[:, 1]; w = y > 600; Y, R = y[w], r[w]; big = R > 380; inner = Y[big].min(); u = Y - inner
    prof = np.array(sorted({(round(a, 4), round(b, 4)) for a, b in zip(u[big], R[big])})); tread = prof[(prof[:, 0] > 50) & (prof[:, 0] < 110)]; rt = float(np.interp(P.TAPING, tread[:, 0], tread[:, 1]))
    add(f"車輪の直径 ({nm}, 踏面中心)", 2 * rt, P.WHEEL_D); add(f"フランジの高さ ({nm})", R.max() - rt, P.FLANGE_H); add(f"リムの幅 ({nm}, 側面の栓は除く)", u[R > 400].max(), P.RIM_W)
    f = prof[(prof[:, 0] > 20) & (prof[:, 0] < 48)]; f = f[np.argsort(f[:, 1])]; add(f"フランジの厚さ ({nm}, 踏面から10mm)", float(np.interp(rt + 10, f[:, 1], f[:, 0])), P.FLANGE_T)
    if sg > 0: yl = inner
add("車輪の内面距離", yl + inner, P.BACK_TO_BACK); add("軸距", T.WB * 1000, P.WHEELBASE)
sec = np.array(K.rail_section(24))[:, :2] * 1000; a = -math.atan(1 / 40.0); sec = sec @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])   # 敷設時の傾き 1/40 を戻して測る
add("レールの高さ (50kgN)", np.ptp(sec[:, 1]), P.RAIL_H); add("レールの底の幅", np.ptp(sec[:, 0]), P.RAIL_BASE); hd = sec[sec[:, 1] > sec[:, 1].max() - 45]; add("レールの頭の幅", np.ptp(hd[:, 0]), P.RAIL_HEAD); add("軌間 (直線部)", K.G * 1000, P.GAUGE)
# 接触計算に使った断面と、メッシュの断面の最大のずれ
q = np.array(P.wheel_profile(18)); m, *_ = T.wheel_section(); m = np.c_[m[:, 1] * 1000, (T.R0 - m[:, 0]) * 1000]; add("計算の断面とモデルの断面のずれ (最大)", float(np.abs(m - q).max()), 0.0)
# 円を多角形で近似したことによる誤差
n = 384; add("車輪を多角形にした誤差 (最大)", 430 * (1 - math.cos(math.pi / n)), 0.0)
worst = max(abs(a - b) for _, a, b in rows); print(f"最大の差 {worst:.3f} mm → {'1mm以内' if worst <= 1 else '1mmを超える箇所あり'}"); sys.exit(worst > 1)
