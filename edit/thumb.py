"""サムネイル (1080x1920)。使い方: python thumb.py <h2のフレーム.png> <出力.jpg> [接触点x y (1080x1920の座標)]"""
import sys, cv2, numpy as np
from gfx import *
src, out = sys.argv[1:3]; cx, cy = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (450, 1120)
img = fit(cv2.cvtColor(cv2.imread(src), cv2.COLOR_BGR2RGB), 1080, 1920); f = img.astype(np.float32); y = np.linspace(0, 1, 1920)[:, None, None]
f = (f - 110) * 1.12 + 118; f *= 1 - .62 * np.clip((.36 - y) / .36, 0, 1) ** .8; img = np.clip(f, 0, 255).astype(np.uint8)
put(img, text("なぜ3両目で", 138, "dela", WHITE, 16, (0, 0, 0), 10), 540, 250); put(img, text("{脱線}したのか？", 138, "dela", WHITE, 17, (0, 0, 0), 12), 540, 440)
cv2.circle(img, (int(cx), int(cy)), 150, (8, 9, 11), 24, cv2.LINE_AA); cv2.circle(img, (int(cx), int(cy)), 150, RED, 14, cv2.LINE_AA)
S = text("[ここを登った？]", 98, "zen", WHITE, 14, (255, 255, 255), 8); arrow(img, (cx + 250, cy + 262), (cx + 118, cy + 122), RED, 26, 70, 8); put(img, S, min(cx + 330, 700), cy + 330)
put(img, rrect(560, 84, 42, INK, .80), 540, 1700); put(img, text("推定再現CG｜原因は調査中", 42, "noto"), 540, 1699)
cv2.imwrite(out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 93])
