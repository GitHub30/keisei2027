"""脱線の境界: 輪重抜けを 2.5% 刻みで振り、外れる最小値を求める (折れ角 20 mrad)。"""
import json, os, numpy as np
from multiprocessing import Pool
import derail_sim as D
SDF = None
def init():
    global SDF; SDF = D.build_sdf()
def job(a):
    mu, wd, un, kk = a
    r = D.run(mu_o=mu, mu_i=mu, unload=un, widen=wd, kink=kk, s_start=-12., s_end=9., nsave=900, sdf=SDF)[:, 0]
    i = np.where(r[:, 11] > 27)[0]
    return dict(mu=mu, widen=wd, unload=un, kink=kk, lift=float(r[:, 11].max()), off=bool(r[:, 1].max() > 80), s_top=float(r[i[0], 0]) if len(i) else None, s_off=float(r[-1, 0]))
if __name__ == "__main__":
    J = [(mu, w, round(u, 3), 20.) for mu in (.6, .7) for w in (0., 2.5, 9.5) for u in np.arange(.475, .651, .025)]
    J += [(mu, 9.5, .6, k) for mu in (.6, .7) for k in (12., 14., 16., 18.)]
    with Pool(4, init) as p: R = p.map(job, J, chunksize=1)
    json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "threshold.json"), "w"), indent=0)
    for mu in (.6, .7):
        for w in (0., 2.5, 9.5):
            c = [r for r in R if r["mu"] == mu and r["widen"] == w and r["kink"] == 20. and r["off"]]
            m = min(c, key=lambda r: r["unload"]) if c else None
            print(f"mu={mu} 拡大{w}mm: 外れる最小の輪重抜け =", m and (m["unload"], "頭頂に乗る位置 s=%.2f" % m["s_top"], "外れる位置 s=%.2f" % m["s_off"]))
    for r in R:
        if r["kink"] != 20.: print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
