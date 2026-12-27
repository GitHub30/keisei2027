"""車輪・レール断面 (単位 mm)。シミュレーションとBlenderモデルの両方がこの1ファイルを参照する。

出典 / 前提
- レール: JIS E 1101 50kgN (高さ153・底部幅127・頭部幅65・腹部厚15, 頭頂R300/R80/R13)
- 車輪径860・軸距2100・フランジ角69.3°: 運輸安全委員会 RA2022-2-1 (京成 青砥駅) の7800形諸元
- 車輪内面距離1360 / リム幅125 / フランジ高さ28: 標準軌通勤車の代表値 (当該車の実測値は未公表)
"""
import numpy as np

WHEEL_D = 860.0
WHEELBASE = 2100.0
BACK_TO_BACK = 1360.0
RIM_W = 125.0
FLANGE_H = 28.0
FLANGE_T = 33.0          # 踏面基準から10mm下での厚さ
FLANGE_ANGLE = 69.3      # deg
TAPING = 65.0            # 内面から車輪踏面中心まで
RAIL_H, RAIL_BASE, RAIL_HEAD, RAIL_WEB = 153.0, 127.0, 65.0, 15.0
GAUGE = 1435.0


def _arc(cx, cy, r, a0, a1, n):
    a = np.radians(np.linspace(a0, a1, n))
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def wheel_profile(n=14):
    """内面(フランジ背面)を x=0、踏面基準円を (65, 0)、下向きを -z とする輪郭 (フランジ→踏面→面取り)。"""
    al = np.radians(FLANGE_ANGLE)
    # フランジ直線部: (FLANGE_T, -10) を通り傾き角 al
    px, pz = FLANGE_T, -10.0
    d = np.array([np.cos(al), np.sin(al)])            # 踏面方向(上向き)
    # のど部 R14: 踏面(勾配1/20)と直線部に接する
    R1 = 14.0
    tread = lambda x: (x - TAPING) / 20.0             # 1/20勾配 (外側ほど径が小さい = z が上がる)
    t_dir = np.array([1.0, 1 / 20.0]); t_dir /= np.linalg.norm(t_dir)
    # 円中心は踏面線の下側、直線部の外側(右)
    n_t = np.array([t_dir[1], -t_dir[0]])             # 下向き法線
    n_f = np.array([d[1], -d[0]])                     # 右下向き法線
    A = np.array([n_t, n_f])
    c = np.linalg.solve(A, np.array([n_t @ np.array([TAPING, 0.0]) + R1, n_f @ np.array([px, pz]) + R1]))
    p_t = c - n_t * R1; p_f = c - n_f * R1
    # フランジ先端 R: 直線部に接し、z=-FLANGE_H に接する円
    R2 = 11.0
    # 中心 = (cx, -H+R2) , 直線部からの距離 R2 (左上側)
    cz = -FLANGE_H + R2
    # n_f·(center) = n_f·p - R2
    cx = (n_f @ np.array([px, pz]) - R2 - n_f[1] * cz) / n_f[0]
    q_f = np.array([cx, cz]) + n_f * R2
    ang_f = np.degrees(np.arctan2(q_f[1] - cz, q_f[0] - cx))
    # 背面側 R16: 先端から内面(x=0)へ
    R3 = cx
    back = _arc(cx, -FLANGE_H + R3, R3, 180, 270, n)  # x=0 → 先端
    back = back[back[:, 1] <= 5]
    tip = _arc(cx, cz, R2, -90, ang_f, n)
    face = np.linspace(q_f, p_f, 8)
    a0 = np.degrees(np.arctan2(p_f[1] - c[1], p_f[0] - c[0])); a1 = np.degrees(np.arctan2(p_t[1] - c[1], p_t[0] - c[0]))
    if a0 < 0: a0 += 360
    if a1 < 0: a1 += 360
    throat = _arc(c[0], c[1], R1, a0, a1, n)
    xs = np.linspace(p_t[0], RIM_W - 8, 24)
    tr = np.c_[xs, tread(xs)]
    end = np.array([[RIM_W - 3, tread(RIM_W - 3) + 1.2], [RIM_W, tread(RIM_W) + 5.0]])
    pts = np.vstack([back, tip[1:], face[1:], throat[1:], tr[1:], end])
    return pts


def rail_profile(n=10, half=False):
    """50kgN断面。頭頂中央を (0,0)、下向き -z。閉ポリゴン(時計回り)。"""
    hw = RAIL_HEAD / 2
    top = []
    # R300 (|x|<=~12) , R80, R13, 側面1/40
    xs = np.linspace(0, 12, n); z1 = -(300 - np.sqrt(300**2 - xs**2)); top += list(zip(xs, z1))
    # R80 接続 (接線連続)
    th0 = np.arcsin(12 / 300.0); c80 = np.array([12 - 80 * np.sin(th0), z1[-1] - 80 * np.cos(th0)])
    # R13 は R80 と 側面(x≈hw)に内接
    side_x = hw - 0.35
    k = 13.0; cx13 = side_x - k
    dd = np.sqrt((80 - k) ** 2 - (cx13 - c80[0]) ** 2); c13 = np.array([cx13, c80[1] + dd])
    v = c13 - c80; th1 = np.arctan2(v[0], v[1])
    for t in np.linspace(th0, th1, n)[1:]:
        top.append((c80[0] + 80 * np.sin(t), c80[1] + 80 * np.cos(t)))
    for t in np.linspace(th1, np.pi / 2, n + 4)[1:]:
        top.append((c13[0] + k * np.sin(t), c13[1] + k * np.cos(t)))
    # 側面 1/40 で頭部下端へ
    head_b = -36.0
    top.append((hw, head_b))
    # 頭部下あご 1:2.75 で腹部へ, 上首R
    wt = RAIL_WEB / 2
    top.append((hw - 2.0, head_b - 2.0))
    neck_z = head_b - 2.0 - (hw - 2.0 - wt - 9) / 2.75
    top.append((wt + 9, neck_z))
    for t in np.linspace(0, 1, 6)[1:]:
        a = t * np.pi / 2
        top.append((wt + 9 - 9 * np.sin(a) , neck_z - 1.5 - 12 * (1 - np.cos(a))))
    # 腹部
    base_z = -RAIL_H; bw = RAIL_BASE / 2
    foot_t = 11.5
    foot_top_in = base_z + foot_t + (bw - wt - 14) / 4.0
    top.append((wt, foot_top_in + 16))
    for t in np.linspace(0, 1, 6)[1:]:
        a = t * np.pi / 2
        top.append((wt + 14 * (1 - np.cos(a)), foot_top_in + 16 * (1 - np.sin(a))))
    top.append((bw - 1.5, base_z + foot_t))
    top.append((bw, base_z + foot_t - 2.5)); top.append((bw, base_z + 1.5)); top.append((bw - 1.5, base_z))
    r = np.array(top)
    if half: return r
    l = r[::-1].copy(); l[:, 0] *= -1
    return np.vstack([r, l[:-1]])


if __name__ == "__main__":
    w = wheel_profile(); r = rail_profile()
    print("wheel z min", w[:, 1].min(), "width", w[:, 0].min(), w[:, 0].max())
    print("rail h", r[:, 1].min(), "base", np.ptp(r[:, 0]))
    # フランジ直線部の角度
    s = np.diff(w, axis=0); a = np.degrees(np.arctan2(s[:, 1], s[:, 0])); print("max flange angle", a[(a > 0) & (a < 90)].max())
    # 遊間: 軌間1435 (レール頭頂14mm下) に対する輪軸
    x10 = np.interp(-10, w[w[:, 0] > 17][:20, 1], w[w[:, 0] > 17][:20, 0])
    print("flange thickness@10mm", x10, " flange-to-flange", BACK_TO_BACK + 2 * x10, " total clearance", GAUGE - BACK_TO_BACK - 2 * x10)
    print("車輪が内側へ落ちるのに必要な軌間 ≈", x10 + BACK_TO_BACK + RIM_W, "→ 拡大量", x10 + BACK_TO_BACK + RIM_W - GAUGE)
