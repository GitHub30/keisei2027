"""条件マップ (最終版)。摩擦係数5 × 輪重抜け5 × 折れ角3 × 軌間拡大3 = 225通りを分割実行する。
脱線の判定は「外軌側の車輪がレール頭部を越えて外側へ外れたか」。
使い方: python sweep2.py <分割番号 0..N-1> <N>  (一括なら 0 1)"""
import os, sys, json, numpy as np
from multiprocessing import Pool
import derail_sim as D
SDF = None
MUS = (.3, .4, .5, .6, .7); UNS = (0., .15, .3, .45, .6); KINKS = (0., 10., 20.); WID = (0., 2.5, 9.5)
def init():
    global SDF; SDF = D.build_sdf()
def job(a):
    mu, un, wd, kk = a
    r = D.run(mu_o=mu, mu_i=mu, unload=un, widen=wd, kink=kk, s_start=-12.0, s_end=9.0, nsave=1200, sdf=SDF)[:, 0]
    s, lift = r[:, 0], r[:, 11]
    first = s < s[0] + 1.0                      # 走り出し1mで浮いたら初期条件の不具合なので数えない
    ok = bool(lift[first].max() < 0.5)
    m = s > -5
    der = bool(r[:, 1].max() > 80)               # 車輪がレール頭部を越えて外側へ外れた (登って戻った場合は含めない)
    def cross(h):                               # 分岐器の2m手前以降で浮きが h mm を超えた最初の位置
        i = np.where((s > -2) & (lift > h))[0]
        return float(s[i[0]]) if len(i) else None
    n = m & (s < 3.0)
    return dict(ok=ok, mu=mu, unload=un, widen=wd, kink=kk, derail=der, s_end=float(s[-1]),
                lift=float(lift[m].max()), s_peak=float(s[m][lift[m].argmax()]),
                lift_near=float(lift[n].max()), s_peak_near=float(s[n][lift[n].argmax()]),
                pre=float(lift[~m].max()), s3=cross(3), s10=cross(10), s20=cross(20), s26=cross(26),
                QP=float(np.percentile(-r[m, 5] / np.maximum(r[m, 6], 500.), 95)))
if __name__ == "__main__":
    i, n = int(sys.argv[1]), int(sys.argv[2])
    jobs = [(mu, un, w, k) for k in KINKS for w in WID for mu in MUS for un in UNS][i::n]
    with Pool(4, init) as p: res = p.map(job, jobs, chunksize=1)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"map_{i}.json"), "w"), indent=0)
    print(i, len(res), "ok", sum(r["ok"] for r in res), "derail", sum(r["derail"] and r["ok"] for r in res))
