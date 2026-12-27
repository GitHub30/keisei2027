"""空撮シーンの下ごしらえ: 国土地理院の空中写真タイルを1枚に合成し、PLATEAU (3D Tiles, Draco) をローカル座標の npz に変換する。
座標: 原点 lat0=35.7135 lon0=139.8165, x=東, y=北, z=標高 (地面≈0)。使い方: python prepare_city.py <作業フォルダ>"""
import sys, os, io, json, math, glob, struct, urllib.request, numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
W = sys.argv[1]; LAT0, LON0 = 35.7135, 139.8165; KX = math.cos(math.radians(LAT0)) * 111319.49; KY = 110946.3
UA = {"User-Agent": "aerial-tile-fetch/1.0"}


def t2ll(x, y, z): n = 2 ** z; return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n)))), x / n * 360 - 180
def ll2t(la, lo, z): n = 2 ** z; return (lo + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * n


def mosaic(z, w, s, e, n, name):
    x0, y0 = (int(v) for v in ll2t(n, w, z)); x1, y1 = (int(v) for v in ll2t(s, e, z)); os.makedirs(f"{W}/gsi/{z}", exist_ok=True)
    def get(a):
        x, y = a; p = f"{W}/gsi/{z}/{x}_{y}.jpg"
        if not os.path.exists(p):
            try: open(p, "wb").write(urllib.request.urlopen(urllib.request.Request(f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", headers=UA), timeout=30).read())
            except Exception as ex: return a, None
        return a, p
    J = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]; im = Image.new("RGB", (256 * (x1 - x0 + 1), 256 * (y1 - y0 + 1)), (90, 90, 88)); miss = 0
    with ThreadPoolExecutor(4) as ex:
        for (x, y), p in ex.map(get, J):
            if p: im.paste(Image.open(p), (256 * (x - x0), 256 * (y - y0)))
            else: miss += 1
    la1, lo0 = t2ll(x0, y0, z); la0, lo1 = t2ll(x1 + 1, y1 + 1, z); box = [(lo0 - LON0) * KX, (la0 - LAT0) * KY, (lo1 - LON0) * KX, (la1 - LAT0) * KY]
    im.save(f"{W}/gsi/{name}.jpg", quality=93); json.dump(box, open(f"{W}/gsi/{name}.json", "w")); print(name, im.size, "tiles", len(J), "missing", miss, "box", [round(v) for v in box])


def ecef2enu(P):
    a = 6378137.0; f = 1 / 298.257222101; e2 = f * (2 - f); la, lo = math.radians(LAT0), math.radians(LON0); N = a / math.sqrt(1 - e2 * math.sin(la) ** 2)
    O = np.array([N * math.cos(la) * math.cos(lo), N * math.cos(la) * math.sin(lo), N * (1 - e2) * math.sin(la)])
    R = np.array([[-math.sin(lo), math.cos(lo), 0], [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)], [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]])
    return (P - O) @ R.T


def tiles():
    import DracoPy
    U = []; UB = []; T = []; k = 0; os.makedirs(f"{W}/city", exist_ok=True)
    for p in sorted(glob.glob(f"{W}/plateau/bldg2/*.b3dm")):
        b = open(p, "rb").read(); _, _, L, fj, fb, bj, bb = struct.unpack("<4s6I", b[:28]); g = b[28 + fj + fb + bj + bb:]; jl = struct.unpack("<I", g[12:16])[0]; J = json.loads(g[20:20 + jl]); bi = g[20 + jl + 8:]
        C = np.array(J["extensions"]["CESIUM_RTC"]["center"]); nb = json.loads(b[28:28 + fj])["BATCH_LENGTH"]; view = lambda i: bi[J["bufferViews"][i].get("byteOffset", 0):][:J["bufferViews"][i]["byteLength"]]
        for pr in J["meshes"][0]["primitives"]:
            d = pr["extensions"]["KHR_draco_mesh_compression"]; M = DracoPy.decode(view(d["bufferView"])); P = np.array(M.points, float); P = ecef2enu(np.c_[P[:, 0], -P[:, 2], P[:, 1]] + C); F = np.array(M.faces); at = {}
            for a in M.attributes: at[a["unique_id"]] = np.array(a["data"])
            V = P[F]; bid = at[d["attributes"]["_BATCHID"]].reshape(-1)[F[:, 0]].astype(int); mt = J["materials"][pr["material"]]; tx = mt.get("pbrMetallicRoughness", {}).get("baseColorTexture")
            if tx is None: U.append(V); UB.append(bid + k)
            else:
                im = J["images"][J["textures"][tx["index"]].get("source", 0) if "source" in J["textures"][tx["index"]] else list(J["textures"][tx["index"]]["extensions"].values())[0]["source"]]; I = Image.open(io.BytesIO(view(im["bufferView"]))).convert("RGB"); n = f"tex_{len(T):02d}.jpg"; I.save(f"{W}/city/{n}", quality=92)
                uv = at[d["attributes"]["TEXCOORD_0"]][F]; np.savez_compressed(f"{W}/city/tex_{len(T):02d}.npz", V=V.astype(np.float32), uv=uv.astype(np.float32), bid=bid + k); T.append((n, len(V), I.size))
        k += nb
    U = np.concatenate(U); UB = np.concatenate(UB); np.savez_compressed(f"{W}/city/plain.npz", V=U.astype(np.float32), bid=UB)
    z = U[:, :, 2]; print("plain tris", len(U), "buildings", len(np.unique(UB)), "x", U[:, :, 0].min().round(), U[:, :, 0].max().round(), "y", U[:, :, 1].min().round(), U[:, :, 1].max().round(), "z", np.percentile(z, [0, 5, 50, 99, 100]).round(1)); print("textured", T)


if __name__ == "__main__":
    mosaic(18, 139.8085, 35.7078, 139.8250, 35.7202, "hi"); mosaic(16, 139.7900, 35.6950, 139.8430, 35.7330, "mid"); tiles()
