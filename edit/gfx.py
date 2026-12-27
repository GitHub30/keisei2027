"""合成用の描画部品 (文字スプライト・図形・トーン)。画像は RGB uint8 の numpy 配列。"""
import os, functools, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FD = os.environ.get("KEISEI_FONTS", "/tmp/claude-0/s/566420577236/scratchpad/fonts"); W, H = 1080, 1920
WHITE, YEL, RED, INK, DIM, GRN, CYA = (255, 255, 255), (255, 222, 20), (255, 66, 54), (12, 13, 16), (176, 181, 189), (60, 214, 120), (120, 214, 255)
FN = dict(zen=("ZenKakuGothicNew-Black.ttf", None), dela=("DelaGothicOne-Regular.ttf", None), noto=("NotoSansJP%5Bwght%5D.ttf", 800), notom=("NotoSansJP%5Bwght%5D.ttf", 600), num=("Oswald%5Bwght%5D.ttf", 600), mp=("MPLUS1%5Bwght%5D.ttf", 850))


@functools.lru_cache(None)
def font(n, s):
    p, w = FN[n]; f = ImageFont.truetype(f"{FD}/{p}", s)
    if w: f.set_variation_by_axes([w])
    return f


def runs(t, col):
    """{黄} [赤] <水色> の印を色つきの断片に分ける。"""
    out = []; c = col; b = ""
    for ch in t:
        if ch in "{[<": out.append((b, c)); b = ""; c = {"{": YEL, "[": RED, "<": CYA}[ch]
        elif ch in "}]>": out.append((b, c)); b = ""; c = col
        else: b += ch
    out.append((b, c)); return [(a, c) for a, c in out if a]


@functools.lru_cache(4000)
def text(t, size, fn="zen", col=WHITE, sw=0, sc=(0, 0, 0), shadow=0, lh=1.18, align="c", track=0):
    """文字スプライト (前乗算 RGBA float32)。複数行と色分けに対応。"""
    f = font(fn, size); L = [runs(l, col) for l in t.split("\n")]; pad = sw + shadow * 2 + 6; wid = lambda r: sum(f.getlength(a) + track * len(a) for a, _ in r); ws = [wid(r) for r in L]; asc, desc = f.getmetrics(); lhp = int(size * lh)
    w = int(max(ws)) + 2 * pad; h = lhp * (len(L) - 1) + asc + desc + 2 * pad; im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im); sh = Image.new("L", (w, h), 0); ds = ImageDraw.Draw(sh)
    def go(dr, fill, stroke):
        for i, r in enumerate(L):
            x = pad + (0 if align == "l" else (max(ws) - ws[i]) / 2 if align == "c" else max(ws) - ws[i]); y = pad + i * lhp
            for a, c in r:
                for ch in (a if track else [a]): dr.text((x, y), ch, font=f, fill=(fill or (*c, 255)), stroke_width=stroke, stroke_fill=(fill or (*sc, 255))); x += f.getlength(ch) + (track if track else 0)
    if shadow: go(ds, 255, sw + 2); sh = sh.filter(ImageFilter.GaussianBlur(shadow))
    if sw:                                                 # 縁取りの中に残る小さなすき間は縁の色で埋める (黒い点に見えるため)
        go(d, None, sw); M = np.asarray(im).copy(); n, lb, st, _ = cv2.connectedComponentsWithStats((M[..., 3] < 200).astype(np.uint8), connectivity=4)
        for k in range(1, n):
            x, y, a, b, ar = st[k]
            if x > 0 and y > 0 and x + a < w and y + b < h and ar < (size * .11) ** 2: M[cv2.dilate((lb == k).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (*sc, 255)
        im = Image.fromarray(M)
    im2 = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d2 = ImageDraw.Draw(im2); go(d2, None, 0); im = Image.alpha_composite(im, im2); A = np.asarray(im, np.float32) / 255; A = A.copy(); A[..., :3] *= A[..., 3:]
    if shadow: s = np.asarray(sh, np.float32)[..., None] / 255 * .75; A = np.concatenate([A[..., :3], A[..., 3:] + s * (1 - A[..., 3:])], -1)
    return A


@functools.lru_cache(400)
def rrect(w, h, r, col, a=1.0, border=0, bcol=WHITE):
    k = 3; im = Image.new("RGBA", (w * k, h * k), (0, 0, 0, 0)); d = ImageDraw.Draw(im); d.rounded_rectangle((0, 0, w * k - 1, h * k - 1), r * k, fill=(*col, int(255 * a)), outline=(*bcol, 255) if border else None, width=border * k); im = im.resize((w, h), Image.LANCZOS)
    A = np.asarray(im, np.float32) / 255; A = A.copy(); A[..., :3] *= A[..., 3:]; return A


def put(img, S, x, y, a=1.0, s=1.0, anchor="c", rot=0.0):
    """スプライト S を (x,y) に置く。anchor: c=中央, l=左中央, r=右中央, t=上中央, tl=左上。"""
    if a <= 0.003: return
    if s != 1.0 or rot:
        h, w = S.shape[:2]; nw, nh = max(2, int(w * s)), max(2, int(h * s))
        if rot: c, q = abs(np.cos(np.radians(rot))), abs(np.sin(np.radians(rot))); bw, bh = int(nw * c + nh * q) + 2, int(nw * q + nh * c) + 2; M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, s); M[0, 2] += bw / 2 - w / 2; M[1, 2] += bh / 2 - h / 2; S = cv2.warpAffine(S, M, (bw, bh), flags=cv2.INTER_LINEAR)
        else: S = cv2.resize(S, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    h, w = S.shape[:2]; x0 = int(round(x - (w / 2 if anchor in "ct" else 0 if anchor in ("l", "tl") else w))); y0 = int(round(y - (0 if anchor in ("t", "tl") else h / 2))); X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(img.shape[1], x0 + w), min(img.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    P = S[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]; R = img[Y0:Y1, X0:X1].astype(np.float32); R = R * (1 - P[..., 3:] * a) + P[..., :3] * (255 * a); img[Y0:Y1, X0:X1] = np.clip(R + .5, 0, 255).astype(np.uint8)


def ease(t): t = min(1, max(0, t)); return 1 - (1 - t) ** 3
def smooth(t): t = min(1, max(0, t)); return t * t * (3 - 2 * t)


def pop(t, d=.20):
    """出現の弾み: (不透明度, 倍率)。"""
    if t < 0: return 0.0, 1.0
    u = min(1, t / d); c = 1.9; e = 1 + (c + 1) * (u - 1) ** 3 + c * (u - 1) ** 2; return min(1, t / (d * .45)), .62 + .38 * e


def line(img, p, q, col=WHITE, w=5, ol=3):
    p, q = (tuple(int(round(v * 8)) for v in k[:2]) for k in (p, q))
    if ol: cv2.line(img, p, q, (8, 9, 11), w + 2 * ol, cv2.LINE_AA, 3)
    cv2.line(img, p, q, col, w, cv2.LINE_AA, 3)


def poly(img, P, col, w=5, ol=3):
    P = (np.asarray([k[:2] for k in P], float) * 8).round().astype(np.int32).reshape(-1, 1, 2)
    if ol: cv2.polylines(img, [P], False, (8, 9, 11), w + 2 * ol, cv2.LINE_AA, 3)
    cv2.polylines(img, [P], False, col, w, cv2.LINE_AA, 3)


def dot(img, p, r, col, ol=3, ocol=(8, 9, 11)):
    c = tuple(int(round(v * 8)) for v in p[:2])
    if ol: cv2.circle(img, c, int((r + ol) * 8), ocol, -1, cv2.LINE_AA, 3)
    cv2.circle(img, c, int(r * 8), col, -1, cv2.LINE_AA, 3)


def dim(img, p, q, col=YEL, w=5, cap=16):
    """寸法線 (両端に直角の止め)。"""
    p, q = np.array(p[:2], float), np.array(q[:2], float); d = q - p; L = np.linalg.norm(d); d = d / L if L > 1e-6 else np.array([1., 0]); n = np.array([-d[1], d[0]]) * cap
    line(img, p, q, col, w); [line(img, k - n, k + n, col, w) for k in (p, q)]


def arrow(img, p, q, col=YEL, w=14, head=38, ol=4):
    p, q = np.array(p[:2], float), np.array(q[:2], float); d = q - p; L = np.linalg.norm(d)
    if L < 4: return
    head = min(head, L * .8); d /= L; n = np.array([-d[1], d[0]]); b = q - d * head; P = np.array([p + n * w / 2, b + n * w / 2, b + n * head * .72, q, b - n * head * .72, b - n * w / 2, p - n * w / 2])
    P = (P * 8).round().astype(np.int32).reshape(-1, 1, 2); cv2.polylines(img, [P], True, (8, 9, 11), ol * 2, cv2.LINE_AA, 3); cv2.fillPoly(img, [P], col, cv2.LINE_AA, 3)


def label(img, t, p, at, size=44, a=1.0, col=WHITE, s=1.0, box=True, lead=True, lc=WHITE, fn="noto"):
    """引き出し線つきの札。p=指す点, at=札の中心。"""
    if a <= 0: return
    S = text(t, size, fn, col, 0 if box else 7, shadow=0 if box else 6); h, w = S.shape[:2]
    if lead and a > .5:                                    # 引き出し線は札の縁から出す
        dx, dy = p[0] - at[0], p[1] - at[1]; k = min(1.0, (w + 22) / 2 / max(abs(dx), 1e-6), (h + 2) / 2 / max(abs(dy), 1e-6)); line(img, p, (at[0] + dx * k, at[1] + dy * k), lc, 4, 2); dot(img, p, 9, lc)
    if box: put(img, rrect(w + 22, h + 2, 14, INK, .82), *at, a, s)
    put(img, S, at[0], at[1], a, s)


_v = None; _g = None
def grade(img, seed=0, vig=.30, grain=1.2, con=1.05, sat=1.05):
    """軽い仕上げ: コントラスト・彩度・周辺減光・粒子。"""
    global _v, _g
    h, w = img.shape[:2]
    if _v is None or _v.shape[:2] != (h, w): y, x = np.mgrid[0:h, 0:w].astype(np.float32); r = np.hypot((x / w - .5) * 1.25, (y / h - .5) * 1.1); _v = np.clip((r - .28) / .52, 0, 1)[..., None] ** 1.6
    if _g is None: _g = cv2.GaussianBlur(np.random.default_rng(0).normal(size=(H + 256, W + 256)).astype(np.float32), (0, 0), .7); _g /= _g.std()
    F = img.astype(np.float32); m = F.mean(-1, keepdims=True); F = m + (F - m) * sat; F = (F - 118) * con + 118 - 1; F *= 1 - vig * _v; r = np.random.default_rng(seed); i, j = r.integers(0, 255, 2); F += (_g[i:i + h, j:j + w] * grain)[..., None]; return np.clip(F, 0, 255).astype(np.uint8)


def fit(im, w, h, sharp=.35):
    """拡大 + 弱い輪郭強調。"""
    if im.shape[1] != w or im.shape[0] != h: im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LANCZOS4 if w > im.shape[1] else cv2.INTER_AREA)
    if sharp: b = cv2.GaussianBlur(im, (0, 0), 1.3); im = cv2.addWeighted(im, 1 + sharp, b, -sharp, 0)
    return im
