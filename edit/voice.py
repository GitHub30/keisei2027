"""ナレーション候補の検査・選択・整音・時刻合わせ。
  python voice.py check <候補dir>                 … 全候補を音声認識して読みとピッチを表示 (asr.json に保存)
  python voice.py build <候補dir> <出力dir> [行ID ...]  … pick.json の候補を整音し、文字ごとの発話時刻 (align.json) を書き出す"""
import sys, os, json, glob, subprocess, difflib, re, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); SR = 48000; SC = json.load(open(HERE + "/../tts/script.json"))["lines"]; TXT = {l["id"]: l["text"] for l in SC}


def rd(p, sr=SR): return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True).stdout, np.float32).copy()


def wr(p, x): subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-c:a", "pcm_s24le", p], input=x.astype(np.float32).tobytes(), check=True)


def model(th=4):
    from faster_whisper import WhisperModel
    return WhisperModel("large-v3-turbo", device="cpu", compute_type="int8", cpu_threads=th)


def f0(x):
    r = []
    for i in range(0, len(x) - 1024, 512):
        w = x[i:i + 1024] * np.hanning(1024)
        if np.sqrt((w ** 2).mean()) < .01: continue
        ac = np.correlate(w, w, "full")[1023:]; k = ac[32:133].argmax() + 32
        if ac[k] > .4 * ac[0]: r.append(16000 / k)
    return float(np.median(r)) if r else 0.0


def check(d):
    m = model(); out = {}
    for p in sorted(glob.glob(d + "/L*.wav")):
        x = rd(p, 16000); s, _ = m.transcribe(x, language="ja", beam_size=2); t = "".join(k.text for k in s); n = os.path.basename(p)[:-4]; out[n] = dict(text=t, f0=f0(x), len=len(x) / 16000); print(f"{n} {len(x) / 16000:5.2f}s F0 {out[n]['f0']:.0f} | {t}", flush=True)
    json.dump(out, open(d + "/asr.json", "w"), ensure_ascii=False, indent=1)


def env(x, w=480):
    n = len(x) // w; return np.sqrt((x[:n * w].reshape(n, w) ** 2).mean(1) + 1e-12)


def tighten(x, gap_max, pause=None, head=.03, tail=.10):
    """前後の無音を切り、文中の長すぎる間を gap_max 秒まで詰める (0.01秒刻み、切り口はクロスフェード)。"""
    e = env(x); th = max(e.max() * .022, 1.2e-3); v = e > th; i = np.flatnonzero(v); a, b = max(0, i[0] - int(head * 100)), min(len(v), i[-1] + 1 + int(tail * 100)); seg = []; k = a; run = None; big = 0; bm = 0
    if pause:                                            # 一番長い間を pause 秒まで広げる (山場のため)
        g = np.r_[1, v[a:b].astype(int), 1]; s0 = np.flatnonzero(np.diff(g) == -1); s1 = np.flatnonzero(np.diff(g) == 1); j = (s1 - s0).argmax(); big = int(s1[j] - s0[j]); bm = a + int(s0[j] + s1[j]) // 2
    for j in range(a, b + 1):
        q = j < b and not v[j]
        if q and run is None: run = j
        if not q and run is not None:
            L = j - run
            if L > gap_max * 100 and not (pause and L == big): cut = L - int(gap_max * 100); m0 = run + int(L * .45) - cut // 2; seg.append((k, max(run + 2, m0))); k = max(run + 2, m0) + cut
            run = None
    seg.append((k, b))
    if pause: seg = [(p, q) for s, e_ in seg for p, q in ([(s, bm), (None, pause * 100 - big), (bm, e_)] if s < bm < e_ else [(s, e_)])]
    out = np.zeros(0, np.float32); F = int(.006 * SR); r = np.linspace(0, 1, F, dtype=np.float32)
    for s, t in seg:
        if s is None: out = np.concatenate([out, np.zeros(max(0, int(t * 480)), np.float32)]); continue
        y = x[s * 480:t * 480].copy()
        if len(out) and len(y) > F: y[:F] = y[:F] * r + out[-F:] * (1 - r); out = out[:-F]
        out = np.concatenate([out, y])
    return out


def build(d, o, *ids):
    P = json.load(open(HERE + "/pick.json")); os.makedirs(o, exist_ok=True); m = model(); al = json.load(open(o + "/align.json")) if ids else {}
    for i, t in TXT.items():
        if ids and i not in ids: continue
        c = P["pick"][i]; tp = P.get("tempo", {}).get(i, P["tempo_default"]); g = P.get("gap", {}).get(i, P["gap_default"]); x = tighten(rd(f"{d}/{c}.wav"), g, P.get("pause", {}).get(i))
        y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-af", f"atempo={tp},highpass=f=90,equalizer=f=260:t=q:w=1.0:g=-1.5,equalizer=f=3400:t=q:w=1.1:g=2.0,equalizer=f=9500:t=q:w=.9:g=1.5,acompressor=threshold=-20dB:ratio=2.6:attack=6:release=90:makeup=1", "-f", "f32le", "-"], input=x.tobytes(), capture_output=True).stdout, np.float32).copy()
        act = env(y); act = act[act > act.max() * .1]; y *= .125 / np.sqrt((act ** 2).mean()); pk = np.abs(y).max(); y = np.where(np.abs(y) > .7, np.sign(y) * (.7 + .28 * np.tanh((np.abs(y) - .7) / .28)), y); y = np.pad(y, (0, max(0, round(P.get("min_len", {}).get(i, 0) * SR) - len(y)))); wr(f"{o}/{i}.wav", y)
        z = rd(f"{o}/{i}.wav", 16000); seg, _ = m.transcribe(z, language="ja", beam_size=3, word_timestamps=True); cs = []; 
        for s in seg:
            for w in s.words:
                q = w.word.strip(); cs += [(ch, w.start + (w.end - w.start) * k / max(1, len(q))) for k, ch in enumerate(q)]
        A = "".join(ch for ch, _ in cs); T = [None] * len(t)
        for a, b, n in difflib.SequenceMatcher(None, A, t, autojunk=False).get_matching_blocks():
            for k in range(n): T[b + k] = cs[a + k][1]
        kn = [(k, v) for k, v in enumerate(T) if v is not None]; L = len(y) / SR; X = [-1] + [k for k, _ in kn] + [len(t)]; Y = [0.] + [v for _, v in kn] + [L]; al[i] = dict(len=L, text=t, asr=A, t=[round(float(v), 3) for v in np.interp(range(len(t)), X, Y)], peak=float(pk)); print(f"{i} {c} {L:.2f}s 一致 {len(kn)}/{len(t)} | {A}", flush=True)
    json.dump(al, open(o + "/align.json", "w"), ensure_ascii=False, indent=1); print("合計 %.1fs" % sum(v["len"] for v in al.values()))


if __name__ == "__main__": (check if sys.argv[1] == "check" else build)(*sys.argv[2:])
