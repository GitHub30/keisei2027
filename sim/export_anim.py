"""シミュレーション結果をBlender用の時系列に書き出す (results/anim_*.npz)。

列 (輪軸 i=0:先頭側, 1:後ろ側): s[m], y[m](右=外軌側が正, 線路中心基準), lift_o[m](外軌側車輪の浮き), z[m](輪軸中心の浮き), roll[rad](右下がり正), yaw[rad](線路基準)
- 車輪がレールを越えるまで: derail_sim.py の時間積分そのまま。
- 越えたあと (post=1): 軸ばね荷重による落下 → まくらぎ上面での反発、まくらぎ間隔0.6mの突き上げ、という簡易式でつないだ補間 (演出)。
"""
import os, numpy as np
import derail_sim as D
from profiles import FLANGE_H

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
HB = D.HB; V = 30 / 3.6
SLEEPER = -0.163                    # まくらぎ上面 (レール頭頂基準, m)
CASES = dict(
    base=dict(mu=.3, unload=0., widen=0.), wide=dict(mu=.3, unload=0., widen=9.5), friction=dict(mu=.7, unload=0., widen=0.),
    unload=dict(mu=.3, unload=.6, widen=0.), all=dict(mu=.6, unload=.6, widen=2.5))


def post(s0, y0, vy, z0, vz, zin, vin, yaw0, n=6000, ds=0.004):
    """外軌側の車輪がレール頭部の外側へ外れたあとの運動。s0から24m分。"""
    s = s0 + np.arange(n) * ds; dt = ds / V
    fl = FLANGE_H / 1000.
    floor_ = SLEEPER + fl            # フランジ先端がまくらぎに当たる高さ → 踏面の浮き
    y = np.zeros(n); zo = np.zeros(n); zi = np.zeros(n)
    y[0] = y0; zo[0] = z0; zi[0] = zin
    vo = vz; vi = vin; rng = np.random.default_rng(3); target = 0.185
    for k in range(1, n):
        # 横: 0.1mほど外へ流れて落ち着く (車体側の横剛性で引き戻される)
        vy += (22.0 * (target - y[k - 1]) - 6.0 * vy) * dt
        y[k] = max(y[k - 1] + vy * dt, y0)
        # 縦: 軸ばね荷重+自重で落下。y>0.1 でフランジ背面がレール頭部を外れる
        def fall(z, v, free, g):
            v -= g * dt; z += v * dt
            ph = (s[k] / 0.6) % 1.0
            bump = 0.007 * max(0.0, np.cos(2 * np.pi * (ph - .5))) - 0.006
            lim = floor_ + bump if free else 0.0
            if z < lim:
                z = lim
                if v < 0: v = -0.22 * v if v < -0.35 else 0.0
            return z, v
        zo[k], vo = fall(zo[k - 1], vo, y[k] > 0.100, 34.0)
        zi[k], vi = fall(zi[k - 1], vi, zi[k - 1] < -.005 or y[k] > 0.092, 34.0)
    zo += 0.0015 * np.interp(s, [s0, s0 + 1.5], [0, 1]) * np.sin(2 * np.pi * s / 0.23 + 1)
    yaw = yaw0 * np.exp(-(s - s0) / 3.0) + 0.010 * (1 - np.exp(-(s - s0) / 3.0)) + 0.002 * np.sin(2 * np.pi * s / 2.7)
    return s, y, zo, zi, yaw


def run_case(name, kw, sdf):
    kw = dict(kw); mu = kw.pop("mu")
    r = D.run(mu_o=mu, mu_i=mu, kink=20., s_start=-12., s_end=9., nsave=4200, sdf=sdf, **kw)
    out = {}
    for i in (0, 1):
        q = r[:, i]; s, y, z, ph, ps = q[:, 0], q[:, 1] / 1e3, q[:, 2] / 1e3, q[:, 3], q[:, 4] / 1e3
        zo, zi = z - HB * np.sin(ph), z + HB * np.sin(ph); p = np.zeros(len(s))
        off = y[-1] > .08 if i == 0 else False
        if r[:, 0, 1].max() > 80:              # 先頭軸が外れたケース: 後軸は 1.4m 遅れて同じ動きで外れるとして補間
            if i == 0:
                k = 25; vy = (y[-1] - y[-1 - k]) / ((s[-1] - s[-1 - k]) / V); vz = (zo[-1] - zo[-1 - k]) / ((s[-1] - s[-1 - k]) / V)
                vi = (zi[-1] - zi[-1 - k]) / ((s[-1] - s[-1 - k]) / V)
                ps_ = post(s[-1], y[-1], max(vy, .4), zo[-1], max(vz, -.6), zi[-1], max(vi, -2.5), ps[-1])
            else:
                L = out["a0"]; sh = 0.6; m = np.interp(s[-1] - sh, L[:, 0], L[:, 1]); s2 = np.arange(s[-1] + .004, s[-1] + 24, .004)
                f = np.clip((s2 - s[-1]) / 1.2, 0, 1); f = f * f * (3 - 2 * f)
                ps_ = (s2, (1 - f) * y[-1] + f * np.interp(s2 - sh, L[:, 0], L[:, 1]), (1 - f) * zo[-1] + f * np.interp(s2 - sh, L[:, 0], L[:, 2]),
                       (1 - f) * zi[-1] + f * np.interp(s2 - sh, L[:, 0], L[:, 3]), (1 - f) * ps[-1] + f * np.interp(s2 - sh, L[:, 0], L[:, 4]))
            s, y, zo, zi, ps = (np.concatenate(v) for v in zip((s, y, zo, zi, ps), ps_)); p = np.concatenate([p, np.ones(len(ps_[0]))])
        out[f"a{i}"] = np.c_[s, y, zo, zi, ps, p]
        if i == 0: out["force"] = np.c_[q[:, 0], -q[:, 5], q[:, 6], q[:, 12]]
    np.savez_compressed(os.path.join(OUT, f"anim_{name}.npz"), **out)
    a = out["a0"]; k = a[:, 5] == 0
    print(f"{name:9s} 最大浮き {a[k, 2].max()*1e3:6.2f} mm  @s={a[k][a[k, 2].argmax(), 0]:.2f}  外れる位置 {a[k][-1, 0]:.2f}  後軸 最大浮き {out['a1'][out['a1'][:,5]==0][:,2].max()*1e3:.2f} mm")


if __name__ == "__main__":
    sdf = D.build_sdf()
    for n, kw in CASES.items(): run_case(n, kw, sdf)
