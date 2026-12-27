"""カットごとの映像に、ラベル・字幕・グラフを重ねて1本の映像にする。
使い方: python compose.py <frames dir> <out.mp4> [--range t0:t1] [--still t1,t2,.. --dir 出力先] [--jobs 4] [--raw]
  frames/<cut>/%04d.png (30fps) と frames/<cut>/labels.json, ev.json を読む。無いカットは黒地で代用。"""
import sys, os, json, math, argparse, subprocess, functools, numpy as np, cv2
from multiprocessing import Pool
from gfx import *

HERE = os.path.dirname(os.path.abspath(__file__)); TJ = json.load(open(HERE + "/timing.json")); SY = TJ["sync"]; FPS = 30; CUTS = TJ["cuts"]; FR = None
MAP = json.load(open(HERE + "/../sim/results/map_0.json")); SUBY = 1398


# ---------------------------------------------------------------- 素材
@functools.lru_cache(64)
def lab(shot):
    p = f"{FR}/{shot}/labels.json"; return json.load(open(p)) if os.path.exists(p) else None


@functools.lru_cache(6)
def frame(shot, i, w=W, h=H):
    d = f"{FR}/{shot}"; n = i
    while n >= 0 and not os.path.exists(f"{d}/{n:04d}.png"): n -= 1
    if n < 0: return np.full((h, w, 3), 24, np.uint8)
    return fit(cv2.cvtColor(cv2.imread(f"{d}/{n:04d}.png"), cv2.COLOR_BGR2RGB), w, h)


def pts(shot, key, i, ox=0, oy=0, w=W, h=H):
    L = lab(shot); 
    if not L or key not in L["lab"]: return [(ox + w * .5, oy + h * .5, 1)] * 12
    a = L["lab"][key]; return [(ox + p[0] * w / L["w"], oy + p[1] * h / L["h"], p[2]) for p in a[min(max(i, 0), len(a) - 1)]]


def ev(shot, k, i=None):
    L = lab(shot); v = (L or {}).get("ev", {}).get(k); 
    if v is None: return 0.0
    return v if i is None else v[min(max(i, 0), len(v) - 1)]


# ---------------------------------------------------------------- 共通部品
def chip(img, t, no, title, a=1.0, y=232, x=48):
    """左上の見出し: 番号の丸 + 題。"""
    al, s = pop(t); 
    if al <= 0: return
    al *= a; T = text(title, 58, "zen", WHITE, 0); w = T.shape[1] + (96 if no else 30); put(img, rrect(w + 26, 92, 20, INK, .86), x, y, al, 1, "l"); put(img, rrect(12, 92, 6, RED, 1.0), x, y, al, 1, "l")
    if no: put(img, rrect(66, 66, 33, RED, 1.0), x + 30, y, al, s, "l"); put(img, text(no, 46, "num"), x + 63, y - 2, al, s); put(img, T, x + 106, y, al, 1, "l")
    else: put(img, T, x + 26, y, al, 1, "l")


def note(img, t, y=1512, a=.92, size=27, x=48): S = text(t, size, "notom", (225, 228, 232), 3, (0, 0, 0), 3, align="l", lh=1.35); put(img, S, x, y, a, min(1.0, 905 / S.shape[1]), "l")


def readout(img, x, y, head, val, unit, col=WHITE, a=1.0, size=120, box=True):
    N = text(val, size, "num", col, 0); U = text(unit, int(size * .42), "zen", WHITE, 0); Hd = text(head, 38, "noto", DIM, 0); w = max(N.shape[1] + U.shape[1] - 8, Hd.shape[1]) + 34; h = int(size * 1.12) + 60
    if box: put(img, rrect(w, h, 18, INK, .80), x, y, a, 1, "tl")
    put(img, Hd, x + 14, y + 6, a, 1, "tl"); put(img, N, x + 14, y + 30 + size * .60, a, 1, "l"); put(img, U, x + 6 + N.shape[1], y + 30 + size * .78, a, 1, "l"); return w, h


def tick(img, x, y, r, a=1.0, col=GRN):
    if a <= 0: return
    dot(img, (x, y), r * a, col, 4); 
    if a > .6: P = np.array([(-.45, .02), (-.12, .36), (.48, -.34)]) * r + (x, y); poly(img, P, (255, 255, 255), max(4, int(r * .24)), 0)


def train(img, t, y, state, a=1.0, x0=90, w=900):
    """8両編成の絵。state[i]: 0=ふつう 1=無事 2=注目 3=脱線。左が先頭。"""
    n = 8; g = 10; cw = (w - g * (n - 1)) / n
    for i in range(n):
        s = state.get(i, 0) if isinstance(state, dict) else 0; x = x0 + i * (cw + g); pul = .5 + .5 * math.sin(t * 9); col = {0: (120, 26, 34), 1: (190, 32, 42), 2: (225, 38, 46), 3: (255, 48, 40)}[s]; dy = 0; rot = 0
        if s == 3: dy = 9; rot = -4
        put(img, rrect(int(cw), 62, 12, col, 1.0, 4 if s >= 2 else 0, YEL if s == 2 else WHITE), x + cw / 2, y + dy, a * (.55 if s == 0 else 1), 1 + (.06 * pul if s == 2 else 0), "c", rot); put(img, rrect(int(cw) - 14, 9, 2, (245, 240, 235), .95), x + cw / 2, y + 6 + dy, a * (.4 if s == 0 else .9), 1, "c", rot); put(img, text(str(i + 1), 34, "num", WHITE, 0), x + cw / 2, y - 16 + dy, a * (.6 if s == 0 else 1))
        if s == 1: tick(img, x + cw / 2, y + 62, 24, a)
        if s == 2: put(img, text("?", 62, "dela", YEL, 6), x + cw / 2, y + 74, a, 1 + .1 * pul)
        if s == 3: put(img, text("×", 60, "zen", RED, 6), x + cw / 2, y + 74, a)


def subtitle(img, t):
    for s in TJ["subs"]:
        if s["t0"] <= t < s["t1"]:
            T = s["text"]; n = len([c for c in T if c not in "{}[]<>"]); sz = 92 if n <= 9 else 84 if n <= 11 else 76 if n <= 12 else 70; S = text(T, sz, "zen", WHITE, 13, (0, 0, 0), 5); k = min(1.0, 920 / S.shape[1]); a, sc = pop(t - s["t0"], .15); put(img, S, 500, SUBY, a, sc * k)   # 右端のボタン列 (x>950) を避ける


def stamp(img, t, txt, x, y, size=190, rot=-7, col=RED):
    if t < 0: return
    a = min(1, t / .06); s = 1 + 1.3 * max(0, 1 - t / .13) ** 2; put(img, text(txt, size, "dela", col, 16, (255, 255, 255), 7), x, y, a, s, "c", rot)


def bg_blur(shot, i, dark=.34):
    im = cv2.resize(frame(shot, i), (270, 480), interpolation=cv2.INTER_AREA); im = cv2.GaussianBlur(im, (0, 0), 9); return np.clip(cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32) * dark + 6, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 各カット (img=下地, t=カット内の秒, i=フレーム, T=カットの長さ)
def hook(img, t, a=1.0):
    y = 262; put(img, text("なぜ3両目で", 104, "dela", WHITE, 14, (0, 0, 0), 6), 540, y, a); put(img, text("脱線したのか？", 128, "dela", YEL, 16, (0, 0, 0), 6), 540, y + 144, a)


def h1(img, t, i, T):
    hook(img, t); L2 = 1.18; st = {0: 1 if t > .42 else 2} | ({1: 1 if t > L2 + .42 else 2} if t > L2 - .05 else {}); train(img, t, 566, st)


def h2(img, t, i, T):
    lift = max((ev("h2", "lift") or [0])[:i + 1] or [0]); a = 1 - smooth((t - .75) / .25)
    if a > 0: hook(img, t, a); train(img, t, 566, {0: 1, 1: 1, 2: 2}, a)
    tc = SY["h2_end"] + .25; m = smooth((t - .9) / .25)
    if m > 0:                                             # 浮きのメーター
        x, y0, y1 = 92, 1180, 420; yy = lambda v: y0 + (y1 - y0) * v / 32; put(img, rrect(210, 960, 24, INK, .70), 28, 800, m, 1, "l"); put(img, rrect(34, y0 - y1, 12, (60, 64, 72), .95), x, (y0 + y1) / 2, m)
        v = max(0, min(lift, 30)) if t < tc else 0; hgt = int(max(6, y0 - yy(v))); put(img, rrect(34, hgt, 10, RED if v > 20 else YEL, 1.0), x, y0 - hgt / 2, m)
        for q in (0, 10, 20): put(img, text(str(q), 38, "num", DIM), x + 34, yy(q), m, 1, "l")
        if m > .9: line(img, (x - 34, yy(28)), (x + 128, yy(28)), (255, 255, 255), 5)
        put(img, text("28", 46, "num", WHITE), x + 34, yy(28) - 30, m, 1, "l"); put(img, text("フランジ\nの高さ", 28, "noto", WHITE, lh=1.12), x + 40, yy(28) + 38, m, 1, "c")
        put(img, text("車輪の浮き", 34, "noto", WHITE), 133, 352, m); put(img, text(f"{max(0, lift):.0f}mm" if t < tc else "落下", 62, "num" if t < tc else "zen", RED if (v > 20 or t >= tc) else YEL), 133, 1236, m)
    stamp(img, t - tc, "脱線", 690, 560, 250)
    if m > 0: note(img, "京成は国に「車輪がレールに乗り上がり脱線に至った可能性がある」と報告\n(朝日新聞 12月26日) / 動きはシミュレーションによる推定", 1520, .95 * m)


def city(img, t, i, T):
    a = smooth(t / .3); put(img, rrect(984, 150, 22, INK, .80), 48, 262, a, 1, "l"); put(img, text("2026年12月23日 {朝8:40ごろ}", 56, "zen"), 540, 232, a); put(img, text("京成押上線 押上 → 京成曳舟(東京都墨田区)", 38, "noto", (222, 226, 232)), 540, 298, a)
    b = 1 - smooth((t - 3.3) / .4)
    for k, (key, name, dx, dy, t0) in enumerate((("skytree", "東京スカイツリー", 0, -190, .25), ("station", "押上駅", -230, -150, .55), ("mark", "脱線が始まった場所", 250, -210, .95))):
        p = pts("city", key, i)[0]; al, s = pop(t - t0)
        if al * b > 0 and p[2] > 0 and 20 < p[0] < 1060 and p[1] > 420: q = (min(max(p[0] + dx, 190), 860), max(p[1] + dy, 400)); al *= 1 if k or p[1] > 480 else 0; label(img, name, p, q, 42 if k != 2 else 48, al * b, RED if k == 2 else WHITE, s, lc=RED if k == 2 else WHITE)
    c = smooth((t - 3.5) / .3)
    if c > 0:
        p = pts("city", "stop", i)[0]; q = (560, max(470, min(p[1] - 330, 700)))
        if p[2] > 0: label(img, "約500m走って停止", p, q, 50, c, YEL, 1, lc=YEL)
    d = pop(t - SY["derail"] + .1)[0]
    if d > 0: put(img, rrect(984, 176, 22, INK, .80), 48, 1186, d, 1, "l"); train(img, t, 1152, {2: 3, 3: 3}, d)
    note(img, "地図: © OpenStreetMap contributors / 建物: 国土交通省 PLATEAU\n写真: 国土地理院 全国最新写真 / 停車の様子は報道をもとにした推定", 1520, a * .95, 25)


def scar(img, t, i, T):
    chip(img, t, "", "手がかり"); tip = pts("scar", "tip", i)[0]; mk = pts("scar", "mark", i)[0]; D = pts("scar", "dim", i); a, s = pop(t - SY["scar_mark"])
    if a > 0: label(img, "車輪が乗り上げた跡", mk, (690, mk[1] - 250), 50, a, YEL, s, lc=YEL)
    a, s = pop(t - SY["scar_dim"] + 1.0)
    if a > 0 and tip[1] < 1330: label(img, "ポイント", tip, (812, tip[1] - 100), 46, a, WHITE, s)
    b = smooth((t - SY["scar_dim"]) / .5)
    if b > 0: n = max(2, int(2 + b * (len(D) - 2) + .5)); poly(img, D[:n], RED, 9); dot(img, D[0], 13, RED); dot(img, D[n - 1], 13, RED); m = D[len(D) // 2]; x = min(m[0] - 170, 700); put(img, text("1m", 128, "num", RED, 11, (255, 255, 255), 5), x + 22, m[1] + 8, b); put(img, text("約", 64, "zen", RED, 9, (255, 255, 255), 5), x - 78, m[1] + 24, b)
    note(img, "押上駅から約171mの地点(時事通信・TBSほかの報道)\nポイントの先端から1mと仮定。跡の形は計算をもとにした推定", 1520)


def flange(img, t, i, T):
    chip(img, t, "", "車輪を止めるもの"); p = pts("flange", "h", i); f = pts("flange", "fl", i)[0]; r = pts("flange", "rail", i)[0]; a = smooth((t - .15) / .25)
    if a > 0: label(img, "レール", r, (max(150, r[0] - 90), r[1] - 170), 46, a, WHITE)
    b = smooth((t - SY["flange_h"]) / .3)
    if b > 0: x = 96; [line(img, (k[0], k[1]), (k[0] + x * b, k[1]), YEL, 4) for k in p]; dim(img, (p[0][0] + x * b, p[0][1]), (p[1][0] + x * b, p[1][1]), YEL, 8, 18); put(img, text("28mm", 96, "num", YEL, 9, (0, 0, 0), 5), min(p[0][0] + x + 36, 836), min(p[0][1], p[1][1]) - 66, b)
    a, s = pop(t - SY["flange"])
    if a > 0: label(img, "フランジ", f, (690, f[1] - 330), 74, a, YEL, s, lc=YEL, fn="zen")


def gauge(img, t, i, T):
    chip(img, t, "1", "線路の幅"); L, R, R2 = pts("gauge", "L", i)[0], pts("gauge", "R", i)[0], pts("gauge", "R2", i)[0]; y = max(L[1], R[1]) + 8; t0 = ev("gauge", "t0") * T; t1 = ev("gauge", "t1") * T; tm = ev("gauge", "tm") * T; a = smooth(t / .3)
    if a > 0: dim(img, (L[0], y), (R2[0], y), YEL if t < t0 else RED, 8, 22)
    if t < t0:
        u = smooth((t - tm + .05) / .4); put(img, text("基準 1435mm" if u < .05 else "基準より {+2.5〜9.5mm}", 60, "zen", WHITE, 9, (0, 0, 0), 5), 540, y + 74, a); 
        if u > .3: put(img, text("事故の前の検査値(報道により差)", 34, "noto", (225, 228, 232), 5, (0, 0, 0), 3), 540, y + 136, u)
    else:
        v = 9.5 + (82 - 9.5) * smooth((t - t0) / (t1 - t0)); put(img, text(f"+{v:.0f}mm", 128, "num", RED, 11, (255, 255, 255), 6), 540, y + 92, 1); w = smooth((t - t1) / .2)
        if w > 0: label(img, "ここで初めて落ちる", pts("gauge", "wR", i)[1], (330, pts("gauge", "wR", i)[2][1] - 120), 50, w, WHITE, 1)
    note(img, "+82mm = 車輪とレールの断面から計算した値 / 映像の広がりは実寸")


def lathe(img, t, i, T):
    chip(img, t, "2", "削りたての車輪"); a, s = pop(t - 1.35); put(img, rrect(700, 112, 20, INK, .84), 190, 392, a, 1, "l"); put(img, text("事故の{前日}に車輪を削った", 52, "zen"), 540, 392, a, s)
    b = smooth((t - 2.3) / .3); put(img, rrect(760, 124, 18, INK, .78), 160, 520, b, 1, "l"); put(img, text("京急は「規定通りの作業」と説明\n音や振動を防ぐための定期作業", 36, "noto", (228, 231, 235), lh=1.36), 540, 520, b)
    note(img, "3・4両目の車輪を12月22日に削正(報道より) / 機械の形はイメージ")


def fresh(img, t, i, T):
    chip(img, 9, "2", "削りたての車輪"); a, s = pop(t - .25); y = 480
    if a > 0:
        put(img, rrect(820, 300, 24, INK, .82), 130, y, a, 1, "l"); u = smooth((t - .5) / 1.1); put(img, text("車輪とレールの摩擦", 44, "noto", (225, 228, 232)), 540, y - 100, a); x0, x1 = 200, 880; put(img, rrect(x1 - x0, 44, 12, (58, 62, 70), 1), (x0 + x1) / 2, y - 10, a); w = int((x1 - x0) * (.36 + .52 * u)); put(img, rrect(max(20, w), 44, 12, RED if u > .5 else YEL, 1), x0 + w / 2, y - 10, a)
        put(img, text("使い込んだ車輪" if u < .4 else "[削りたて] → 登りやすい", 52, "zen"), 540, y + 82, a)
    note(img, "棒の長さはイメージ。今回の摩擦の大きさは調査中")


def y2008(img, t, i, T):
    chip(img, t, "", "過去の例"); a, s = pop(t - .15); put(img, rrect(860, 190, 22, INK, .84), 110, 420, a, 1, "l"); put(img, text("2008年 JR尾久駅の構内", 58, "zen"), 540, 382, a); b, s2 = pop(t - 1.35); put(img, text("車輪を削って {3日後}に脱線", 58, "zen"), 540, 460, b, s2)
    note(img, "出典: 運輸安全委員会 鉄道事故調査報告書 RA2008-02-1 / 映像はイメージ\n報告書は、重さの減少と摩擦の増加が「関与した可能性」を指摘", 1520)


def grid(img, t, red=-1.0, a=1.0, x0=198, y0=520, s=46, sx=54):
    """225通りの結果。横=重さの抜け(5)×線路の広がり(3)、縦=摩擦(5)×折れ角(3)。"""
    U, M_, WD, K_ = [0, .15, .3, .45, .6], [.3, .4, .5, .6, .7], [0, 2.5, 9.5], [0, 10, 20]; put(img, rrect(984, 900, 28, INK, .72), 48, y0 + 392, a, 1, "l")
    for n, r in enumerate(MAP):
        c = U.index(r["unload"]) * 3 + WD.index(r["widen"]); q = M_.index(r["mu"]) * 3 + K_.index(r["kink"]); x = x0 + c * sx + (c // 3) * 9; y = y0 + (14 - q) * s + ((14 - q) // 3) * 9; k = (c + (14 - q)) / 28; al = pop(t - k * .75, .16)
        if al[0] <= 0: continue
        if r["derail"] and red >= 0: z = pop(red - (c - 12 + (14 - q)) * .05, .25); R = 15 + 7 * z[0] * z[1]; rp = (red * 1.4) % 1; dot(img, (x, y), R, RED if z[0] > .3 else (150, 156, 166), 5, WHITE if z[0] > .3 else (8, 9, 11)); put(img, text("×", 34, "zen", WHITE), x, y - 1, z[0])
        else: dot(img, (x, y), 14 * al[1], (150, 156, 166) if red < 0 else (96, 101, 110), 0)
    xe = x0 + 14 * sx + 36; ye = y0 + 14 * s + 36; ax = smooth((t - .2) / .4) * a
    if ax > .5: arrow(img, (x0 - 20, ye + 40), (xe + 24, ye + 40), (235, 238, 242), 8, 26, 0); arrow(img, (x0 - 58, ye + 4), (x0 - 58, y0 - 34), (235, 238, 242), 8, 26, 0)
    put(img, text("車輪にかかる重さの抜け 0 → 60%", 38, "noto"), (x0 + xe) / 2, ye + 84, ax); put(img, text("摩\n擦", 38, "noto", lh=1.05), x0 - 104, (y0 + ye) / 2, ax); put(img, text("0.7", 32, "num", DIM), x0 - 104, y0, ax); put(img, text("0.3", 32, "num", DIM), x0 - 104, ye - 36, ax)


def map_(img, t, i, T):
    chip(img, t, "", "条件を変えて全部計算"); n = int(225 * min(1, max(0, t / .95))); grid(img, t); put(img, text(f"{{{n}}}通り", 120, "dela", WHITE, 10, (0, 0, 0), 5), 540, 382, 1); note(img, "点1つ=1回の計算 (摩擦5×重さの抜け5×線路の広がり3×折れ角3)")


def map2(img, t, i, T):
    r = t - SY["six"]; chip(img, 9, "", "条件を変えて全部計算"); grid(img, 9, r); put(img, text("脱線 [6] / 225" if r > 0 else "脱線したのは…", 112, "dela", WHITE, 10, (0, 0, 0), 5), 540, 382, 1, pop(r)[1] if r > 0 else 1); note(img, "点1つ=1回の計算 (摩擦5×重さの抜け5×線路の広がり3×折れ角3)")


HB, PH, PC = 92, 440, 480                                 # 見出し帯・断面パネルの高さ


def tags(img, shot, k, y0, h, a=1.0, dx=-270, dy=-262):
    """断面の図に「車輪」「レール」の名前を直接のせる (動きに追従)。"""
    p, q = pts(shot, "tip", k, 0, y0, W, h)[0], pts(shot, "top", k, 0, y0, W, h)[0]; a *= smooth((p[1] + dy - y0 - 20) / 20)
    put(img, text("車輪", 46, "zen", WHITE, 7, (40, 22, 4), 2), p[0] + dx, p[1] + dy, a); put(img, text("レール", 42, "zen", WHITE, 7, (20, 26, 34), 2), q[0] - 100, q[1] + 104, a)


def split(img, t, i, T):
    img[:] = (10, 11, 14); tb = t - SY["cutB0"]; ib = int(round(tb * 30))
    def panel(y, shot, k, head, sub, ok_t, tt):
        img[y + HB:y + HB + PH] = frame(shot, k, W, PH); v = ev(shot, "lift", k); a = smooth(tt / .2); tags(img, shot, k, y + HB, PH); cv2.rectangle(img, (0, y), (W, y + HB - 1), (26, 28, 34), -1); put(img, rrect(12, HB, 2, YEL), 0, y + HB / 2, a, 1, "l"); put(img, text(head, 60, "zen", align="l"), 30, y + HB / 2 - 2, a, 1, "l"); put(img, text(sub, 36, "noto", (222, 226, 232)), 1050, y + HB / 2, a, 1, "r")
        z = y + HB; put(img, text("車輪の浮き", 36, "noto", (222, 226, 232), 5, (0, 0, 0), 3), 1044, z + 46, a, 1, "r"); put(img, text(f"{max(0, v):.1f}mm", 104, "num", YEL if v > .5 else WHITE, 8, (0, 0, 0), 4), 1048, z + 130, a, 1, "r"); al, s = pop(ok_t)
        if al > 0: S = text("脱線しない" if shot == "cutA" else "戻った", 48, "zen", WHITE, 0); w = S.shape[1] + 84; put(img, rrect(w, 78, 39, (18, 120, 62), .96), 1048 - w / 2, z + 262, al, s); tick(img, 1048 - w + 40, z + 262, 23, al); put(img, S, 1048 - w / 2 + 28, z + 260, al, s)
    panel(196, "cutA", i, "{幅だけ}広げた", "報道の最大値 +9.5mm", t - SY["cutA_ok"] - .1, t); y2 = 196 + HB + PH + 10
    if tb >= 0: panel(y2, "cutB", ib, "{摩擦だけ}上げた", "摩擦係数 0.3 → 0.6", t - SY["cutB_ret"] - .1, tb)
    else: panel(y2, "cutB", 0, "{摩擦だけ}上げた", "摩擦係数 0.3 → 0.6", -1, 1); img[y2:y2 + HB + PH] = (img[y2:y2 + HB + PH] * (.30 + .70 * smooth((tb + .15) / .15))).astype(np.uint8)
    note(img, "車輪とレールを切って正面から見たところ / 動きは計算値そのまま")


def load(img, t, i, T):
    chip(img, t, "3", "脱線した6通りの共通点"); a, s = pop(t - SY["load_mu"]); wR = pts("load", "wR", i); tw = t - SY["load_w"]; th = t - SY["load_half"]
    k = [("A", "高い摩擦", "摩擦係数 0.6以上", t - SY["load_mu"]), ("B", "重さの抜け", "半分以上 軽くなる", tw)]
    for j, (n, h, d, tt) in enumerate(k):
        al, sc = pop(tt); x = 284 + j * 512; put(img, rrect(488, 150, 22, INK if j == 0 or th < 0 else (96, 16, 16), .86, 4, YEL if tt < 1.2 else (90, 94, 102)), x, 376, al, sc); put(img, text("{" + h + "}", 60, "zen"), x, 352, al, sc); put(img, text(d, 35, "noto", (226, 229, 234)), x, 414, al)
    if tw > 0:
        al = smooth(tw / .3); q = smooth(th / .7); g = 1 - .6 * q; c = RED if q > .3 else WHITE; x = wR[2][0]; yb = wR[2][1] - 6; Ln = 150 * g; arrow(img, (x, yb - Ln * al), (x, yb), c, 62 * min(1, Ln * .8 / 92), 92, 6); put(img, text(f"{100 * g:.0f}%", 118 if q < 1 else 132, "num", c, 10, (0, 0, 0), 5), x + 216, yb - 92, al); put(img, text("車輪にかかる重さ", 34, "noto", (232, 234, 238), 5, (0, 0, 0), 3), x + 222, yb - 10, al)
    note(img, "6通りとも、ポイントの折れ角は最大(20mrad)の条件 / 車輪以外は省略\n2008年の事故の報告書も、この2つが「関与した可能性」を指摘", 1520)


CY = 176 + HB + PC + 6                                   # 下段の映像が始まる高さ


def climb(img, t, i, T):
    y = 176; z = y + HB; L = ev("cutC", "lift", i); L = L if L < -3 else max((ev("cutC", "lift") or [0])[:i + 1] or [0]); s_ = ev("cutC", "s", i); over = t - SY["climb_over"] - .30; cv2.rectangle(img, (0, y), (W, z - 1), (26, 28, 34), -1); put(img, rrect(12, HB, 2, RED), 0, y + HB / 2, 1, 1, "l"); put(img, text("{全部}重ねた", 60, "zen", align="l"), 30, y + HB / 2 - 2, 1, 1, "l"); put(img, text("摩擦0.6×重さ60%減×幅+2.5mm", 36, "noto", (222, 226, 232)), 1050, y + HB / 2, 1, 1, "r")
    img[z:z + PC] = frame("cutC", i, W, PC); fell = L < -3; tags(img, "cutC", i, z, PC, smooth(t / .2) * (1 - smooth((over + .1) / .15)), -150, -214); cv2.rectangle(img, (0, z + PC), (W, z + PC + 5), (240, 240, 240), -1)
    put(img, text("車輪の浮き", 36, "noto", (222, 226, 232), 5, (0, 0, 0), 3), 1044, z + 46, 1, 1, "r"); put(img, text("落下" if fell else f"{max(0, L):.0f}mm", 112, "zen" if fell else "num", RED if L > 20 or fell else YEL if L > 1 else WHITE, 8, (0, 0, 0), 4), 1048, z + 134, 1, 1, "r")
    if s_ > 0: put(img, text(f"ポイントから {s_:.1f}m", 38, "noto", WHITE, 6, (0, 0, 0), 3), 1044, z + 222, 1, 1, "r")
    if L >= 26 and not fell: Z, Q = ev("cutC", "lift"), ev("cutC", "s"); k = next(j for j, v in enumerate(Z) if v >= 26); on = Q[k - 1] + (Q[k] - Q[k - 1]) * (26 - Z[k - 1]) / (Z[k] - Z[k - 1]); al, sc = pop((i - k) / 30); put(img, text(f"{{{on:.1f}m}}でレールの上へ", 46, "zen", WHITE, 8, (0, 0, 0), 4), 1044, z + 424, al, sc, "r")
    stamp(img, over, "脱線", 330, 900, 230); note(img, "車輪の浮きと位置は計算値。落ちた後の動きは推定 / スロー再生")


def mark(img, t, i, T):
    chip(img, t, "", "計算と、実際の跡"); E = pts("mark", "edge", i); B = pts("mark", "band", i); r = pts("mark", "real", i)[0]; a = smooth(t / .3)
    for k in range(5):
        p = pts("mark", f"m{k}", i); 
        if 0 < p[0][1] < 1330: line(img, p[0], p[1], WHITE, 5); put(img, text(f"{k}m", 46, "num", WHITE, 7, (0, 0, 0), 3), p[1][0] - 52, p[1][1] - 4, a)
    b = smooth((t - .1) / .4); n = max(2, int(b * len(B))); poly(img, B[:n], YEL, 26, 4); label(img, "計算 1.4〜2.7m", B[6], (B[6][0] + 250 if B[6][0] < 620 else 800, B[6][1] - 150), 54, b, YEL, 1, lc=YEL, fn="zen"); al, s = pop(t - .45)
    if al > 0: dot(img, r, 20 * s, RED, 6, WHITE); label(img, "実際の跡 約1m", r, (r[0] - 292, r[1] + 122), 56, al, RED, s, lc=RED, fn="zen")
    note(img, "ポイント先端からの距離。計算=フランジの先がレールの上に乗った位置(6通り)")


def end(img, t, i, T):
    a, s = pop(t - SY["end_track"]); b, s2 = pop(t - SY["end_car"]); c, s3 = pop(t - SY["end_inv"])
    hide = 1 - smooth((t - SY["end_inv"] + .1) / .25)
    if t < SY["end_inv"] + .2: chip(img, t, "", "残る謎", hide)
    for x, h, d, al, sc in ((284, "線路？", "ゆがみ・曲線・ポイント", a, s), (796, "車両？", "バランス・ばね・台車", b, s2)):
        al *= hide; put(img, rrect(488, 190, 24, INK, .86, 4, YEL), x, 440, al, sc); put(img, text(h, 88, "dela", YEL), x, 408, al, sc); put(img, text(d, 36, "noto", (226, 229, 234)), x, 494, al)
    if c > 0: put(img, rrect(900, 250, 28, INK, .88, 5, RED), 540, 400, c, s3); put(img, text("原因は [調査中]", 106, "dela"), 540, 362, c, s3); put(img, text("運輸安全委員会が調べています", 44, "noto", (230, 233, 238)), 540, 460, c)
    note(img, "停車の様子は報道をもとにした推定CG / 地図: © OpenStreetMap contributors\n建物: 国土交通省 PLATEAU / 写真: 国土地理院 全国最新写真", 1520, .95, 25)


FX = dict(h1=h1, h2=h2, city=city, scar=scar, flange=flange, gauge=gauge, lathe=lathe, fresh=fresh, y2008=y2008, map=map_, split=split, map2=map2, load=load, climb=climb, mark=mark, end=end)


def tag(img, t):
    S = text("推定再現CG｜原因は調査中", 30, "noto", (240, 242, 245)); put(img, rrect(S.shape[1] + 18, 52, 26, INK, .70), 44, 132, 1, 1, "l"); put(img, S, 50, 131, 1, 1, "l")


def compose(n):
    t = n / FPS; c = next((c for c in CUTS if c["t0"] - 1e-6 <= t < c["t1"] - 1e-6), CUTS[-1]); s = c["shot"]; lt = t - c["t0"]; i = int(round(lt * FPS)); T = c["t1"] - c["t0"]
    if s in ("map", "map2"): img = bg_blur("mark", 0)
    elif s == "split": img = np.zeros((H, W, 3), np.uint8)
    elif s == "climb": img = np.zeros((H, W, 3), np.uint8); f = frame("climb", i, W, H - CY); img[CY:] = f
    else: img = frame(s, i).copy()
    if s not in ("map", "map2", "split"):                  # 切り替わりの弾み + 揺れ
        z = 1 + .045 * (1 - ease(lt / .28)); dx = dy = 0.0; hit = {"h2": SY["h2_end"] + .25, "climb": SY["climb_over"] + .30, "gauge": ev("gauge", "t1") * T + .10}.get(s)
        if hit is not None and lt >= hit: k = math.exp(-(lt - hit) * 6.5) * 22; r = np.random.default_rng(n); dx, dy = r.normal(size=2) * k; z += .0011 * k
        if z > 1.0005 or dx: M = np.array([[z, 0, W / 2 * (1 - z) + dx], [0, z, H / 2 * (1 - z) + dy]], np.float32); img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        img = grade(img, n)
    FX[s](img, lt, i, T)
    if s in ("map", "map2", "split"):                      # 図だけの場面は止まって見えないよう、ゆっくり寄る
        z = 1 + (.016 if s == "split" else .026) * lt / T; img = cv2.warpAffine(img, np.array([[z, 0, 540 * (1 - z)], [0, z, 760 * (1 - z)]], np.float32), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    tag(img, t); subtitle(img, t)
    if c["t0"] > 0 and lt < .10: img = np.clip(img.astype(np.float32) + 70 * (1 - lt / .10), 0, 255).astype(np.uint8)
    return img


def init(fr): global FR; FR = fr; cv2.setNumThreads(1)


def main():
    global FR
    ap = argparse.ArgumentParser(); ap.add_argument("frames"); ap.add_argument("out"); ap.add_argument("--range"); ap.add_argument("--still"); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--crf", default="15"); a = ap.parse_args(); FR = a.frames; N = int(round(TJ["total"] * FPS)); fr = range(0, N)
    if a.still:
        os.makedirs(a.out, exist_ok=True); init(a.frames)
        for x in a.still.split(","): n = int(round(float(x) * FPS)); cv2.imwrite(f"{a.out}/{float(x):06.2f}.png", cv2.cvtColor(compose(n), cv2.COLOR_RGB2BGR))
        return
    if a.range: p, q = a.range.split(":"); fr = range(int(float(p) * FPS), min(N, int(float(q) * FPS)))
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", a.crf, "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709:out_range=tv", a.out], stdin=subprocess.PIPE)
    with Pool(a.jobs, init, (a.frames,)) as pool:
        for k, im in enumerate(pool.imap(compose, fr, 8)):
            ff.stdin.write(im.tobytes())
            if k % 300 == 0: print(k, "/", len(fr), flush=True)
    ff.stdin.close(); ff.wait()


if __name__ == "__main__": main()
