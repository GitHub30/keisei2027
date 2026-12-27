"""BGM・効果音を波形合成で作り、ナレーションと混ぜる (外部の音源は使わない)。
使い方: python audio.py <voice dir> <frames dir> <out.wav>"""
import sys, os, json, subprocess, numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, fftconvolve
VD, FR, OUT = sys.argv[1:4]; SR = 48000; HERE = os.path.dirname(os.path.abspath(__file__)); TJ = json.load(open(HERE + "/timing.json")); SY = TJ["sync"]; C = {c["shot"]: c for c in TJ["cuts"]}; N = int(TJ["total"] * SR) + SR // 2; R = np.random.default_rng(7)


def bp(x, lo, hi, o=2): return sosfilt(butter(o, [lo, min(hi, SR * .49)], "band", fs=SR, output="sos"), x)
def lp(x, f, o=2): return sosfilt(butter(o, f, "low", fs=SR, output="sos"), x)
def hp(x, f, o=2): return sosfilt(butter(o, f, "high", fs=SR, output="sos"), x)
def noise(n): return R.normal(size=int(n))
def tt(d): return np.arange(int(d * SR)) / SR
def db(x): return 10 ** (x / 20)


class Bus:
    def __init__(s): s.b = np.zeros((N, 2))
    def add(s, x, t, g=1.0, pan=0.0):
        i = int(t * SR); x = np.asarray(x, float)
        if i < 0: x = x[-i:]; i = 0
        n = min(len(x), N - i)
        if n <= 0: return
        if x.ndim == 1: s.b[i:i + n, 0] += x[:n] * g * np.sqrt((1 - pan) / 2) * 1.414; s.b[i:i + n, 1] += x[:n] * g * np.sqrt((1 + pan) / 2) * 1.414
        else: s.b[i:i + n] += x[:n] * g


def verb(x, d=1.6, mix=.25, bright=4500, pre=.012):
    n = int(d * SR); ir = np.stack([lp(noise(n), bright) for _ in range(2)], 1) * np.exp(-np.arange(n) / SR * 5.5 / d)[:, None]; ir /= np.sqrt((ir ** 2).sum(0)); ir = np.vstack([np.zeros((int(pre * SR), 2)), ir]); x2 = x if x.ndim == 2 else np.stack([x, x], 1)
    w = np.stack([fftconvolve(x2[:, k], ir[:, k]) for k in (0, 1)], 1); y = np.zeros_like(w); y[:len(x2)] = x2 * (1 - mix * .4); return y + w * mix


# ---------------------------------------------------------------- 効果音
def boom(d=1.5, f0=95, f1=33): t = tt(d); f = f1 + (f0 - f1) * np.exp(-t * 11); return np.tanh(2.2 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 3.4)) + lp(noise(len(t)), 220) * np.exp(-t * 16) * 1.6
def clang(d=1.6, base=310, seed=0):
    r = np.random.default_rng(seed); t = tt(d); y = np.zeros(len(t))
    for k in range(16): f = base * r.uniform(1, 13) ** .98; y += np.sin(2 * np.pi * f * t + r.uniform(0, 6)) * np.exp(-t * r.uniform(3, 16) * (f / 1500 + .5)) / (1 + k * .15)
    return y * .22 + hp(noise(len(t)), 1800) * np.exp(-t * 42) * .7
def crunch(d=1.0, dens=170, seed=1):
    r = np.random.default_rng(seed); n = int(d * SR); y = np.zeros(n + SR)
    for _ in range(int(dens * d)): i = int(r.uniform(0, 1) ** 1.4 * n); L = int(r.uniform(.004, .035) * SR); g = bp(r.normal(size=L), r.uniform(300, 1200), r.uniform(1800, 6500), 1) * np.exp(-np.arange(L) / L * 5) * r.uniform(.2, 1); y[i:i + L] += g * np.exp(-i / n * 1.8)
    return y
def whoosh(d=.42, lo=300, hi=3800, up=True): t = tt(d); n = noise(len(t)); k = np.linspace(0, 1, len(t)); a = bp(n, lo, lo * 3, 1) * (1 - k) + bp(n, hi / 2.5, hi, 1) * k; a = a if up else a[::-1]; return a * np.sin(np.pi * k) ** 1.6
def ding(f=1320, d=.7): t = tt(d); return (np.sin(2 * np.pi * f * t) + .5 * np.sin(2 * np.pi * f * 1.5 * t) + .22 * np.sin(2 * np.pi * f * 3.01 * t)) * np.exp(-t * 7.5) * np.minimum(1, t / .003)
def tock(f=900, d=.09): t = tt(d); return np.sin(2 * np.pi * f * t * (1 + .5 * np.exp(-t * 90))) * np.exp(-t * 62)
def pop_(f=430, d=.16): t = tt(d); return np.sin(2 * np.pi * np.cumsum(f * (1 + 1.1 * np.exp(-t * 34))) / SR) * np.exp(-t * 26)
def clack(seed=0): r = np.random.default_rng(seed); t = tt(.22); return bp(r.normal(size=len(t)), 160, 1500) * np.exp(-t * 46) * 2 + np.sin(2 * np.pi * 72 * t) * np.exp(-t * 24) * 1.4 + np.sin(2 * np.pi * 1130 * t) * np.exp(-t * 40) * .25
def rumble(d, lo=45, hi=520): n = int(d * SR); a = bp(noise(n), lo, hi, 1); b = bp(noise(n), 700, 2600, 1) * .22; m = 1 + .25 * lp(noise(n), 5) / .01 * .002; return (a + b) * m
def squeal(env, seed=3):
    r = np.random.default_rng(seed); n = len(env); t = np.arange(n) / SR; y = np.zeros(n)
    for f, g in ((2140, 1), (3310, .7), (4480, .55), (5870, .3)): w = f * (1 + .006 * np.sin(2 * np.pi * 6.3 * t + f) + .004 * lp(r.normal(size=n), 14) * 40); y += g * np.sin(2 * np.pi * np.cumsum(w) / SR) * (.6 + .4 * np.sin(2 * np.pi * 27 * t + f))
    return (y * .5 + bp(r.normal(size=n), 1800, 7000, 1) * .9) * env


SFX, HIT, BGM, VO = Bus(), Bus(), Bus(), Bus()
for k, L in TJ["lines"].items():
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", f"{VD}/{k}.wav", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout, np.float32); VO.add(x, L["t0"])


def slowmo(shot, end_t):
    """乗り上がり: シミュレーションの浮き量に合わせてきしみ音を強くし、落下で衝撃音。"""
    c = C[shot]; ev = json.load(open(f"{FR}/{shot}/labels.json"))["ev"]; d = c["t1"] - c["t0"]; n = int(d * SR); lift = np.interp(np.arange(n) / SR * 30, range(len(ev["lift"])), ev["lift"]); t = np.arange(n) / SR; pre = np.clip(1 - (t - end_t) / .05, 0, 1); e = np.clip(lift / 28, 0, 1) ** 1.3 * pre
    SFX.add(verb(squeal(lp(e, 12)), 1.2, .3), c["t0"], .075); SFX.add(rumble(d, 38, 300) * (.55 + .45 * pre) * np.minimum(1, t / .08), c["t0"], .95); h = c["t0"] + end_t
    HIT.add(verb(boom(1.8), 1.5, .2, 1800), h, .62); HIT.add(verb(clang(1.6, 260, 4), 1.4, .3), h, .30, -.1); HIT.add(crunch(max(.5, d - end_t), 240), h + .02, .40, .15); HIT.add(crunch(.6, 120, 5), h + .16, .28, -.3)


c = C["h1"]; d = c["t1"] - c["t0"]; SFX.add(rumble(d + .3) * np.minimum(1, np.arange(int((d + .3) * SR)) / SR / .05), 0, 1.0); v = 8.33; s0 = -2.0
for off in (0, -6, -18, -24):
    for ax in (0, -2.1):
        tm = (.3 - s0 - off - ax) / v
        if tm < d + .2: SFX.add(verb(clack(int(-off * 3 - ax)), .8, .25, 2500), tm, .52, -.15); SFX.add(bp(noise(.5 * SR), 90, 1400) * np.exp(-((np.arange(int(.5 * SR)) / SR - .25) / .09) ** 2), tm - .25, .7)
slowmo("h2", SY["h2_end"] + .25); slowmo("climb", SY["climb_over"] + .30)
for n_, c in C.items():
    if c["t0"] > 0: SFX.add(whoosh(.40), c["t0"] - (.36 if n_ == "y2008" else .24), .16 if n_ == "y2008" else .30, R.uniform(-.4, .4))   # y2008 は語頭の「に」にかぶらないよう早めに小さく
S = lambda n, k: C[n]["t0"] + (SY[k] if isinstance(k, str) else k)
c = C["city"]; d = c["t1"] - c["t0"]; wind = lp(bp(noise(d * SR), 120, 900, 1), 700) * (.7 + .3 * np.sin(2 * np.pi * tt(d) / 3.1)); SFX.add(wind[:int(d * SR)] * np.minimum(1, tt(d) / .4) * np.minimum(1, (d - tt(d)) / .4), c["t0"], .55)
for q, f in ((.25, 520), (.55, 600), (.95, 700)): SFX.add(verb(pop_(f), .6, .2), c["t0"] + q, .20)
HIT.add(boom(1.0, 80, 38), S("city", "derail"), .34); SFX.add(verb(ding(880, .8), 1, .3), S("scar", "scar_mark"), .12); SFX.add(verb(tock(1500), .5, .2), S("scar", "scar_dim"), .30); HIT.add(boom(.8, 110, 50), S("scar", "scar_dim") + .5, .26)
SFX.add(verb(tock(1200), .5, .2), S("flange", "flange_h"), .28); SFX.add(verb(ding(990, .8), 1, .3), S("flange", "flange"), .13); d = C["flange"]["t1"] - C["flange"]["t0"]; SFX.add(rumble(d, 40, 260), C["flange"]["t0"], .5)
g = C["gauge"]; ge = json.load(open(f"{FR}/gauge/labels.json"))["ev"]; T_ = g["t1"] - g["t0"]; a, b = g["t0"] + ge["t0"] * T_, g["t0"] + ge["t1"] * T_; SFX.add(verb(tock(1300), .5, .2), S("gauge", "gauge_mm"), .3); d = b - a; t = tt(d); SFX.add(np.sin(2 * np.pi * np.cumsum(70 + 150 * (t / d) ** 1.4) / SR) * np.minimum(1, t / .2) * .5 + bp(noise(len(t)), 200, 900, 1) * .35 * (t / d), a, .20)
for k in range(24): SFX.add(tock(700 + 26 * k, .05), a + d * k / 24, .13)
b_fall = b; HIT.add(verb(boom(1.2, 105, 40), 1.2, .2, 1500), b + .10, .58); HIT.add(verb(clang(1.2, 230, 9), 1.4, .3), b + .10, .20); HIT.add(crunch(.5, 160, 8), b + .11, .26)
c = C["lathe"]; d = c["t1"] - c["t0"]; t = tt(d); cut = bp(noise(len(t)), 2200, 6800, 1) * (.75 + .25 * np.sin(2 * np.pi * 9 * t)) + sum(np.sin(2 * np.pi * f * t + f) for f in (1890, 2760)) * .035; mot = sum(np.sin(2 * np.pi * 59 * k * t) / k for k in (1, 2, 3, 5)) * .30; e = np.minimum(1, t / .1) * np.minimum(1, (d - t) / .25); SFX.add(verb((cut * .42 + mot * .5) * e, .9, .2), c["t0"], .34)
SFX.add(verb(pop_(520), .6, .2), c["t0"] + 1.35, .24); SFX.add(verb(pop_(620), .6, .2), c["t0"] + 2.3, .18); c = C["fresh"]; t = tt(1.1); SFX.add(np.sin(2 * np.pi * np.cumsum(240 + 330 * (t / 1.1) ** 1.3) / SR) * np.minimum(1, t / .05) * np.minimum(1, (1.1 - t) / .1), c["t0"] + .5, .085); SFX.add(verb(ding(740, .7), 1, .3), c["t0"] + 1.6, .12)
c = C["y2008"]; d = c["t1"] - c["t0"]; SFX.add(rumble(d, 45, 420) * np.clip((tt(d) - .25) / .5, .12, 1), c["t0"], .62); [SFX.add(clack(int(k * 9)), c["t0"] + k, .28) for k in (.95, 1.9, 2.9)]; HIT.add(boom(.9, 90, 40), c["t0"] + 1.35, .28)
c = C["map"]; [SFX.add(tock(820 + 9 * k + 160 * (k % 3), .045), c["t0"] + .95 * (k / 44), .15, R.uniform(-.7, .7)) for k in range(44)]; SFX.add(verb(ding(1175, .8), 1, .3), c["t0"] + 1.0, .13)
c = C["map2"]; q = S("map2", "six"); HIT.add(verb(boom(1.3, 100, 36), 1.3, .2, 1600), q, .44); [SFX.add(verb(pop_(360 + 70 * k), .6, .25), q + .05 * k, .30, -.5 + .2 * k) for k in range(6)]
SFX.add(verb(ding(1047, .8), 1, .25), S("split", "cutA_ok") + .1, .15); SFX.add(verb(ding(1319, .8), 1, .25), S("split", "cutB_ret") + .1, .15); SFX.add(whoosh(.35), S("split", "cutB0") - .18, .28); t = tt(1.0); SFX.add(squeal(np.sin(np.pi * t) ** 2, 8), S("split", "cutB_up") - .35, .030)
SFX.add(verb(pop_(460), .6, .2), S("load", "load_mu"), .26); SFX.add(verb(pop_(560), .6, .2), S("load", "load_w"), .26); t = tt(.9); SFX.add(np.sin(2 * np.pi * np.cumsum(420 - 290 * (t / .9)) / SR) * np.minimum(1, t / .05) * np.minimum(1, (.9 - t) / .2), S("load", "load_half"), .13); HIT.add(boom(1.1, 85, 34), S("load", "load_half") + .15, .36)
SFX.add(verb(pop_(700), .6, .2), C["mark"]["t0"] + .45, .28); SFX.add(verb(ding(1047, .9), 1, .3), S("mark", "near"), .12)
c = C["end"]; d = c["t1"] - c["t0"]; w = lp(bp(noise((d + .4) * SR), 120, 900, 1), 700); t = np.arange(len(w)) / SR; SFX.add(w * (.7 + .3 * np.sin(2 * np.pi * t / 3.7)) * np.minimum(1, t / .5) * np.clip((d + .3 - t) / .5, 0, 1), c["t0"], .55); SFX.add(verb(pop_(460), .6, .2), S("end", "end_track"), .26); SFX.add(verb(pop_(560), .6, .2), S("end", "end_car"), .26); HIT.add(verb(boom(1.6, 80, 32), 1.6, .25, 1500), S("end", "end_inv"), .42)

# ---------------------------------------------------------------- BGM (Aマイナー・100BPM の緊張感ある伴奏)
BPM = 100; bt = 60 / BPM; nf = lambda m: 440 * 2 ** ((m - 69) / 12); ch = [(45, [57, 60, 64, 71]), (41, [57, 60, 65, 72]), (38, [57, 62, 65, 69]), (40, [56, 59, 64, 71])]; T = N / SR; bars = int(T / (4 * bt)) + 1
saw = lambda f, d, det=0.0: ((np.arange(int(d * SR)) / SR * f * (1 + det)) % 1) * 2 - 1
def on(t):                                               # 場面ごとの音量・密度
    if t < C["h2"]["t0"] + SY["h2_end"] + .2: return .75, 0
    if t < C["gauge"]["t0"]: return .8, 1
    if t < C["map"]["t0"]: return .9, 2
    if t < C["load"]["t0"]: return 1.0, 3
    if t < C["climb"]["t0"]: return .95, 2
    if t < C["climb"]["t0"] + SY["climb_over"] + .3: return 1.05, 3
    if t < C["end"]["t0"]: return .45, 0
    return .72, 1
for b in range(bars):
    t0 = b * 4 * bt; root, notes = ch[(b // 2) % 4]; d = 4 * bt + .5; t = tt(d); e = np.minimum(1, t / .5) * np.minimum(1, (d - t) / .5)
    for i, m in enumerate(notes): p = sum(saw(nf(m), d, k) for k in (-.004, .0, .0045)) / 3; g, _ = on(t0 + .1); BGM.add(lp(p, 950 + 250 * np.sin(b)) * e, t0, .050 * g, -.6 + .4 * i)
    for k in range(8):
        q = t0 + k * bt / 2; g, lv = on(q)
        x = tt(bt / 2 * .92); BGM.add(np.tanh(1.7 * (lp(saw(nf(root - 12), bt / 2 * .92), 260) + .8 * np.sin(2 * np.pi * nf(root - 12) * x))) * np.exp(-x * 4.5) * np.minimum(1, x / .004), q, (.17 if k % 4 == 0 else .115) * g)
        if lv >= 1: x = tt(.5); m = notes[[0, 2, 1, 3, 2, 1, 3, 2][k]] + 12; f = nf(m); y = np.sin(2 * np.pi * f * x + 1.4 * np.exp(-x * 9) * np.sin(2 * np.pi * f * 2 * x)) * np.exp(-x * 7) * np.minimum(1, x / .002); BGM.add(y, q, .052 * g, .45 * (-1) ** k); BGM.add(y, q + bt * .75, .021 * g, -.45 * (-1) ** k)
        if lv >= 2: [BGM.add(hp(noise(.03 * SR), 7000) * np.exp(-tt(.03) * 130), q + j * bt / 4, (.040 if j == 0 else .022) * g, .2) for j in (0, 1)]
        if lv >= 2 and k % 4 == 0: x = tt(.34); BGM.add(np.sin(2 * np.pi * np.cumsum(46 + 95 * np.exp(-x * 32)) / SR) * np.exp(-x * 9), q, .36 * g)
        if lv >= 3 and k % 4 == 2: x = tt(.16); BGM.add(bp(noise(len(x)), 900, 5200, 1) * np.exp(-x * 26), q, .105 * g)
rs = C["climb"]["t0"]; d = SY["climb_over"] + .28; t = tt(d); SFX.add(bp(noise(len(t)), 400, 6000, 1) * (t / d) ** 2.6, rs, .24); SFX.add(np.sin(2 * np.pi * np.cumsum(110 * 2 ** (1.6 * t / d)) / SR) * (t / d) ** 2, rs, .07)

# ---------------------------------------------------------------- ミックス
def envf(x, a=.012, r=.22):
    e = np.abs(x).max(1) if x.ndim == 2 else np.abs(x); h = 240; q = e[:len(e) // h * h].reshape(-1, h).max(1); y = np.zeros(len(q)); s = 0.0; ka, kr = np.exp(-h / SR / a), np.exp(-h / SR / r)
    for i, v in enumerate(q): s = v + (s - v) * (ka if v > s else kr); y[i] = s
    return np.interp(np.arange(len(e)), np.arange(len(q)) * h + h / 2, y)
tm = np.arange(N) / SR; dip = np.ones(N)                      # 衝撃の直前は伴奏を抜いて「間」を作る
for h, w in ((C["h2"]["t0"] + SY["h2_end"] + .25, .34), (C["climb"]["t0"] + SY["climb_over"] + .30, .34), (b_fall + .10, .26)): dip *= 1 - .92 * np.clip((tm - h + w) / .05, 0, 1) * np.clip((h + .30 - tm) / .30, 0, 1)
BGM.b *= dip[:, None]
ve = np.clip(envf(VO.b) / .16, 0, 1)[:, None]; hE = np.clip(envf(HIT.b, .002, .5) / .4, 0, 1)[:, None]; mix = VO.b * 1.18 + SFX.b * .74 * (1 - .66 * ve) + HIT.b * .95 * (1 - .35 * ve) + BGM.b * .92 * (1 - .60 * ve) * (1 - .45 * hE)
n = int(TJ["total"] * SR); mix = mix[:n]; f = int(.04 * SR); mix[-f:] *= np.linspace(1, 0, f)[:, None]; mix = hp(mix.T, 28).T; pre = OUT + ".pre.wav"
def save(p, x): subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-c:a", "pcm_s24le", p], input=x.astype(np.float32).tobytes(), check=True)
def lufs(p):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", p, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr; s = r[r.rindex("Summary"):]; g = lambda k: float(s.split(k)[1].split()[0]); return g("I:"), g("Peak:")
def limit(x, c=.84):                                     # 先読みリミッター
    e = np.abs(x).max(1); h = 96; q = e[:len(e) // h * h].reshape(-1, h).max(1); q = np.convolve(np.pad(q, 6, "edge"), np.ones(1), "same"); m = np.array([q[i:i + 13].max() for i in range(len(q) - 12)]); g = np.minimum(1, c / np.maximum(m, 1e-6)); k = np.hanning(15); k /= k.sum(); g = np.minimum(np.convolve(np.pad(g, 7, "edge"), k, "valid"), g); return x * np.interp(np.arange(len(x)), np.arange(len(g)) * h + h / 2, g)[:, None]
g = 1.0
for _ in range(4): save(pre, limit(mix * g)); I, P = lufs(pre); print("LUFS %.2f peak %.2f" % (I, P)); g *= db(-14.0 - I)
os.replace(pre, OUT)
for nm, b in (("voice", VO), ("sfx", SFX), ("hit", HIT), ("bgm", BGM)): print(nm, "rms %.4f peak %.3f" % (np.sqrt((b.b ** 2).mean()), np.abs(b.b).max()))
