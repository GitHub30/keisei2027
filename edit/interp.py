"""間引いて描いたフレーム (0000.png, 0002.png, ...) の間を RIFE 4.26 (公式配布, hzwer/RIFE) で補間して 30fps にそろえる。
使い方: python interp.py <RIFEフォルダ> <入力dir> <出力dir> [スレッド数]"""
import sys, os, glob, types, time, numpy as np, torch, torch.nn.functional as F
from PIL import Image
R, src, dst = sys.argv[1:4]; torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 4); torch.set_grad_enabled(False)
_grid = {}
def warp(x, flow):
    k = (flow.shape[2], flow.shape[3])
    if k not in _grid:
        h, w = k; _grid[k] = torch.stack(torch.meshgrid(torch.linspace(-1, 1, w), torch.linspace(-1, 1, h), indexing="xy"), 0)[None]
    f = torch.cat([flow[:, :1] / ((x.shape[3] - 1) / 2), flow[:, 1:2] / ((x.shape[2] - 1) / 2)], 1)
    return F.grid_sample(x, (_grid[k] + f).permute(0, 2, 3, 1), mode="bilinear", padding_mode="border", align_corners=True)
m = types.ModuleType("model"); w = types.ModuleType("model.warplayer"); w.warp = warp; sys.modules["model"] = m; sys.modules["model.warplayer"] = w; sys.path.insert(0, R)
from IFNet_HDv3 import IFNet
net = IFNet().eval(); sd = torch.load(os.path.join(R, "flownet.pkl"), map_location="cpu", weights_only=True); net.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
load = lambda p: torch.from_numpy(np.asarray(Image.open(p).convert("RGB")).copy()).permute(2, 0, 1)[None].float() / 255
os.makedirs(dst, exist_ok=True); P = sorted(glob.glob(src + "/[0-9]*.png")); n = [int(os.path.basename(p)[:-4]) for p in P]; t0 = time.time(); made = 0
for i, (p, a) in enumerate(zip(P, n)):
    q = f"{dst}/{a:04d}.png"
    if os.path.abspath(src) != os.path.abspath(dst) and not os.path.exists(q): Image.open(p).convert("RGB").save(q, compress_level=1)
    if i + 1 == len(P): break
    b = n[i + 1]; need = [k for k in range(a + 1, b) if not os.path.exists(f"{dst}/{k:04d}.png")]
    if not need: continue
    A, B = load(p), load(P[i + 1]); h, wd = A.shape[2:]; ph, pw = (-h) % 64, (-wd) % 64; x = torch.cat([F.pad(A, (0, pw, 0, ph), mode="replicate"), F.pad(B, (0, pw, 0, ph), mode="replicate")], 1)
    for k in need:
        y = net(x, (k - a) / (b - a), [16, 8, 4, 2, 1])[2][-1][0, :, :h, :wd].clamp(0, 1); Image.fromarray((y.permute(1, 2, 0).numpy() * 255 + .5).astype(np.uint8)).save(f"{dst}/{k:04d}.png", compress_level=1); made += 1
print(f"{src}: {len(P)}枚 → 補間 {made}枚 {time.time() - t0:.0f}s")
