"""台車1つぶん (輪軸2 + 台車枠) の曲線通過を時間積分する簡易マルチボディ・シミュレーション。

座標系: x=進行方向, y=右(曲線外側)を正, z=上。左カーブ R。
- 車輪/レールの接触: 断面(1mm未満の刻み)どうしの弾性めり込み(Winkler)を車輪上の数百点で評価し、
  法線力と、すべり(クリープ)に応じた摩擦力(飽和あり)を積分する。二点接触も乗り上がりも同じ式で扱える。
- フランジ接触の横すべり率は ψ/cosδ (アタック角ψ, 接触角δ)。
- 台車枠は剛体、軸箱支持は線形ばね・ダンパ。車体は荷重・遠心力・回転抵抗として与える。

速度・摩擦係数・ばね定数・輪重抜けは公表されていないため仮定値。結論は「条件をどう重ねると乗り上がるか」の
相対比較であり、事故原因の断定ではない。
"""
import json, sys
import numpy as np
from numba import njit
from profiles import wheel_profile, rail_profile, WHEEL_D, BACK_TO_BACK, TAPING, GAUGE, RAIL_H

G9 = 9.81
R0 = WHEEL_D / 2000.0                       # m
HB = (BACK_TO_BACK / 2 + TAPING) / 1000.0   # 車輪踏面中心の左右位置 m


def build_sdf(res=0.1):
    """右レール(外軌)断面の符号付き距離場。x: ゲージ角側が負。単位 mm。"""
    import scipy.ndimage as ndi
    from matplotlib.path import Path
    poly = rail_profile()
    # 傾斜 1/40 (内側へ)
    a = np.arctan(1 / 40.0)
    # 右レール: 頭頂が内側(-x)へ傾く
    M = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    piv = np.array([0, -RAIL_H])
    poly = (poly - piv) @ M.T + piv
    poly[:, 1] -= poly[:, 1].max()
    x = np.arange(-110, 110 + res, res); z = np.arange(-70, 45 + res, res)
    X, Z = np.meshgrid(x, z, indexing="ij")
    ins = Path(poly).contains_points(np.c_[X.ravel(), Z.ravel()]).reshape(X.shape)
    sd = ndi.distance_transform_edt(~ins) * res - ndi.distance_transform_edt(ins) * res
    sd = ndi.gaussian_filter(sd, 1.5)
    gx, gz = np.gradient(sd, res)
    nrm = np.hypot(gx, gz) + 1e-9
    # 頭頂14mm下のゲージ面位置
    j = np.argmin(abs(z + 14.0)); row = sd[:, j]; i = np.argmax(row < 0)
    gauge_face = x[i - 1] + (row[i - 1] / (row[i - 1] - row[i])) * res
    return x[0], z[0], res, sd, gx / nrm, gz / nrm, gauge_face


@njit(cache=True, fastmath=True)
def bil(A, fx, fz):
    i = int(fx); j = int(fz)
    if i < 0 or j < 0 or i >= A.shape[0] - 1 or j >= A.shape[1] - 1:
        return 9e9
    u = fx - i; v = fz - j
    return (1 - u) * ((1 - v) * A[i, j] + v * A[i, j + 1]) + u * ((1 - v) * A[i + 1, j] + v * A[i + 1, j + 1])


@njit(cache=True, fastmath=True)
def wheel_forces(side, y, z, phi, vy, vz, vphi, psi, vpsi, om, V, yrail, zrail, mu, wx, wz, ds, sdf, nx, nz, x0, z0, res, kn, cn, HB, R0, out):
    """side=+1:右(外軌) -1:左(内軌)。輪軸(中心 y,z / ロール phi) から車輪1枚の接触力を返す。
    out: Fy, Fz, Mx(ロール), My(回転トルク), N, 接触角(法線力加重), Fx, 最大めり込み, 接触点x(mm)"""
    Fy = 0.0; Fz = 0.0; Mx = 0.0; My = 0.0; Nsum = 0.0; ang = 0.0; Fxs = 0.0; pmax = 0.0; cx = 0.0
    cph = np.cos(phi); sph = np.sin(phi)
    for k in range(wx.shape[0]):
        # 車輪上の点 (輪軸座標): 横 = side*(wx) , 縦 = -(R0 - 0) + wz
        ly = side * wx[k]; lz = -R0 + wz[k]
        py = y + ly * cph + lz * sph            # phi>0: 右下がり(右が下) を正とする
        pz = z - ly * sph + lz * cph
        rx = side * (py - yrail) * 1000.0; rz = (pz - zrail) * 1000.0
        fx = (rx - x0) / res; fz = (rz - z0) / res
        d = bil(sdf, fx, fz)
        if d < 0.0:
            a = bil(nx, fx, fz); b = bil(nz, fx, fz)
            ny_ = side * a; nz_ = b
            m = np.sqrt(ny_ * ny_ + nz_ * nz_) + 1e-12; ny_ /= m; nz_ /= m
            vpy = vy + (pz - z) * vphi; vpz = vz - (py - y) * vphi
            vn = vpy * ny_ + vpz * nz_
            pr = kn * (-d * 1e-3) * ds[k]
            N = pr - cn * ds[k] * vn * min(1.0, -d / 0.02)
            if N <= 0.0: continue
            ty = nz_; tz = -ny_                 # 接線(外向き横方向が正になる向き)
            cosd = max(0.08, abs(nz_))
            r = R0 - wz[k]
            sx = (V - om * r - side * HB * vpsi) / V
            st = (vpy * ty + vpz * tz) / V - (psi / cosd) * (1.0 if ty >= 0 else -1.0)
            s = np.sqrt(sx * sx + st * st) + 1e-9
            f = mu * np.tanh(165.0 * s / mu) * N
            Fx = -f * sx / s; Ft = -f * st / s
            fy = N * ny_ + Ft * ty; fz_ = N * nz_ + Ft * tz
            Fy += fy; Fz += fz_; Fxs += Fx
            Mx += (pz - z) * fy - (py - y) * fz_
            My += -Fx * r
            Nsum += N; ang += N * np.arctan2(abs(ny_), nz_); cx += N * wx[k]
            if -d > pmax: pmax = -d
    out[0] = Fy; out[1] = Fz; out[2] = Mx; out[3] = My; out[4] = Nsum
    out[5] = ang / Nsum if Nsum > 0 else 0.0; out[6] = Fxs; out[7] = pmax; out[8] = cx / Nsum if Nsum > 0 else 0.0


@njit(cache=True, fastmath=True)
def simulate(par, S_, GW, AL, TW, wx, wz, ds, sdf, nx, nz, x0, z0, res, gface, HB, R0, nsave):
    dt, V, R, cant, mu_o, mu_i, P0, unload, Tyaw, s_end, s_start, kpx, kpy, kpz, mw, Iw, Izz, mb, Izb = par
    a = 1.05; dd = 1.0
    kn = 5.0e10; cn = 1.2e7
    # 状態: 輪軸 i: y,z,phi,psi,om  台車: yb,psib
    y = np.zeros(2); z = np.full(2, R0 + 0.0); ph = np.zeros(2); ps = np.zeros(2); om = np.full(2, V / R0)
    vy = np.zeros(2); vz = np.zeros(2); vph = np.zeros(2); vps = np.zeros(2)
    yb = 0.0; pb = 0.0; vyb = 0.0; vpb = 0.0; fb = 0.0; vfb = 0.0
    # 初期位置: 輪軸ごとに「その場所の」線路中心へ置く (同じ y に置くと折れ角のぶん線路からずれて弾かれる)
    for i in range(2):
        s0 = s_start + (a if i == 0 else -a)
        y[i] = np.interp(s0, S_, AL)
        ps[i] = (np.interp(s0 + .02, S_, AL) - np.interp(s0 - .02, S_, AL)) / .04
        vy[i] = V * ps[i]
    yb = 0.5 * (y[0] + y[1]); pb = 0.5 * (ps[0] + ps[1]); vyb = V * pb
    Ks = 2 * 0.45e6 * 1.0 ** 2; Ixb = 1800.0
    n = int((s_end - s_start) / V / dt); every = max(1, n // nsave)
    rec = np.zeros((n // every + 1, 2, 14)); k = 0
    o = np.zeros(9); o2 = np.zeros(9)
    th_c = cant / 1500.0
    for it in range(n):
        s = s_start + V * it * dt
        ramp = min(1.0, max(0.0, s - s_start) / 6.0)     # 6mかけて曲線・荷重条件へ入る
        Rk = ramp / R
        Fb = 0.0; Mb = 0.0; Rb = 0.0
        for i in range(2):
            si = s + (a if i == 0 else -a)
            g = np.interp(si, S_, GW); al = np.interp(si, S_, AL); tw = np.interp(si, S_, TW)
            hh = 0.02
            dal = (np.interp(si + hh, S_, AL) - np.interp(si - hh, S_, AL)) / (2 * hh)
            dg = (np.interp(si + hh, S_, GW) - np.interp(si - hh, S_, GW)) / (2 * hh)
            dr = dal + dg * 0.5; dl = dal - dg * 0.5
            yr = (GAUGE_M / 2 + g / 2 + al) - gface * 1e-3; yl = -(GAUGE_M / 2 + g / 2 - al) + gface * 1e-3
            zr = -tw * 0.5e-3; zl = tw * 0.5e-3
            wheel_forces(1, y[i], z[i], ph[i], vy[i] - V * dr, vz[i], vph[i], ps[i] - dr, vps[i], om[i], V, yr, zr, mu_o, wx, wz, ds, sdf, nx, nz, x0, z0, res, kn, cn, HB, R0, o)
            wheel_forces(-1, y[i], z[i], ph[i], vy[i] - V * dl, vz[i], vph[i], ps[i] - dl, vps[i], om[i], V, yl, zl, mu_i, wx, wz, ds, sdf, nx, nz, x0, z0, res, kn, cn, HB, R0, o2)
            sg = 1.0 if i == 0 else -1.0
            # 軸箱支持
            rel_y = (y[i] - a * a * 0.5 * Rk) - (yb + sg * a * pb); rel_vy = vy[i] - (vyb + sg * a * vpb)
            rel_p = (ps[i] - sg * a * Rk) - pb; rel_vp = vps[i] - vpb
            Fs = -2 * kpy * rel_y - 2 * 4.0e4 * rel_vy
            Ms = -2 * kpx * dd * dd * rel_p - 2 * 4.0e4 * dd * dd * rel_vp
            # 鉛直: 左右軸箱荷重 (輪重抜けは左右移動として与える)
            W = 2 * P0 - mw * 9.81
            dW = sg * unload * ramp * P0 * 1.5            # 1軸目は外軌→内軌、2軸目は逆 (対角の輪重抜け)
            Kphi = 2 * kpz * dd * dd
            Mroll = -dW - 2 * 2.0e4 * (vph[i] - vfb)
            # 復元: 軸箱ばねのロール剛性 (静たわみ基準)
            Mroll += -Kphi * (ph[i] - fb)
            Rb += Kphi * (ph[i] - fb) + 2 * 2.0e4 * (vph[i] - vfb)
            Fzs = -W - 2 * kpz * (z[i] - R0) - 2 * 2.0e4 * vz[i]
            # 遠心力とカントの差は車体から横力として
            Flat = (2 * P0) * (V * V * Rk / 9.81 - th_c * ramp)
            ay = (o[0] + o2[0] + Fs + mw * (V * V * Rk - 9.81 * th_c * ramp)) / mw
            az = (o[1] + o2[1] + Fzs - mw * 9.81) / mw
            aph = (o[2] + o2[2] + Mroll) / Iw
            aps = ((o2[6] - o[6]) * HB + Ms) / Izz
            aom = (o[3] + o2[3]) / 110.0
            Fb += -Fs + 0.5 * 0.0; Mb += -Ms + sg * a * (-Fs)
            Fb += (Flat - mw * (V * V * Rk - 9.81 * th_c * ramp))
            if it % every == 0 and k < rec.shape[0]:
                r = rec[k, i]
                r[0] = si; r[1] = (y[i] - al) * 1e3; r[2] = (z[i] - R0) * 1e3; r[3] = ph[i]; r[4] = (ps[i] - dr) * 1e3
                r[5] = o[0]; r[6] = o[1]; r[7] = o2[0]; r[8] = o2[1]; r[9] = np.degrees(o[5]); r[10] = o[8]
                r[11] = (z[i] - R0 - HB * np.sin(ph[i]) - zr) * 1e3   # 外軌側車輪の浮き(踏面基準)
                r[12] = o[4]; r[13] = (y[i] + GAUGE_M / 2 - yr) * 1e3
            vy[i] += ay * dt; vz[i] += az * dt; vph[i] += aph * dt; vps[i] += aps * dt; om[i] += aom * dt
            y[i] += vy[i] * dt; z[i] += vz[i] * dt; ph[i] += vph[i] * dt; ps[i] += vps[i] * dt
        Mb += Tyaw * ramp
        vyb += Fb / mb * dt; vpb += Mb / Izb * dt
        yb += vyb * dt; pb += vpb * dt
        vfb += (Rb - Ks * fb - 3.0e4 * vfb) / Ixb * dt; fb += vfb * dt
        if it % every == 0: k += 1
        if y[0] - np.interp(s + a, S_, AL) > 0.085 or z[0] > R0 + 0.06: break
    return rec[:k]


GAUGE_M = GAUGE / 1000.0


def run(mu_o=0.3, mu_i=0.3, unload=0.0, widen=0.0, V=30 / 3.6, R=250.0, cant=30.0, Tyaw=8.0e3, s_end=10.0, s_start=-16.0,
        dt=2.0e-5, P0=39.5e3, slack=5.0, kink=8.0, nsave=4000, sdf=None, kpx=10e6, kpy=6e6, kpz=1.2e6):
    if sdf is None: sdf = build_sdf()
    x0, z0, res, sd, nx, nz, gf = sdf
    wp = wheel_profile(60)
    # 等間隔に再標本化
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(wp, axis=0).T))]
    u = np.arange(0.2, seg[-1], 0.4)
    px = np.interp(u, seg, wp[:, 0]); pz = np.interp(u, seg, wp[:, 1])
    wx = (px + BACK_TO_BACK / 2) / 1000.0; wz = pz / 1000.0; ds = np.full(len(u), 0.4e-3)
    s = np.linspace(-30, 60, 3601)
    gw = slack + widen * np.exp(-((s + 0.5) / 2.0) ** 2)          # 分岐器先端付近で拡大
    # 分岐器先端 (s=0) での折れ角 kink[mrad]: 手前は外側へ kink だけ向いた線路 (0.6mで丸める)
    w_ = 0.3; al = -kink * 1e-3 * (np.logaddexp(0, -s / w_) * w_)
    tw = np.zeros_like(s)
    par = (dt, V, R, cant, mu_o, mu_i, P0, unload, Tyaw, s_end, s_start, kpx, kpy, kpz, 1700.0, 900.0, 950.0, 3500.0, 3200.0)
    rec = simulate(np.array(par), s, gw * 1e-3, al, tw, wx, wz, ds, sd, nx, nz, x0, z0, res, gf, HB, R0, nsave)
    return rec


if __name__ == "__main__":
    import time
    sdf = build_sdf(); print("gauge face offset", sdf[-1])
    for name, kw in dict(
        base=dict(), wide=dict(widen=9.5), mu5=dict(widen=9.5, mu_o=.5, mu_i=.5), mu6=dict(widen=9.5, mu_o=.6, mu_i=.6),
        un=dict(widen=9.5, unload=.35), mu6un=dict(widen=9.5, mu_o=.6, mu_i=.6, unload=.35)).items():
        t = time.time(); r = run(sdf=sdf, **kw)[:, 0]
        m = r[:, 0] > -8
        Q = -r[m, 5]; P = r[m, 6]
        print(f"{name:7s} {time.time()-t:5.1f}s  s_end={r[-1,0]:6.2f} ymax={r[m,1].max():6.2f} liftmax={r[m,11].max():6.2f} psi={np.median(r[m,4]):5.2f}mrad Q/P med={np.median(Q/P):.2f} max={np.percentile(Q/P,99.5):.2f} P={np.median(P)/1e3:.1f} ang={r[m,9].max():.0f}")
