"""YouTube Data API v3 で動画を上げる (再開可能アップロード)。
使い方: python upload.py <動画.mp4> <認証JSON> [--privacy private|unlisted|public]
        python upload.py check <認証JSON> <動画ID>            … 処理の進み具合と公開状態を表示
        python upload.py thumb <認証JSON> <動画ID> <画像.jpg> … サムネイルを設定
        python upload.py privacy <認証JSON> <動画ID> <public|unlisted|private> … 公開状態を変更
認証JSON は {client_id, client_secret, refresh_token} を含むファイル。中身は表示も保存もしない。"""
import sys, os, json, argparse, urllib.request, urllib.parse, urllib.error, time
HERE = os.path.dirname(os.path.abspath(__file__))


def find(d, k):
    if isinstance(d, dict):
        if k in d: return d[k]
        for v in d.values():
            r = find(v, k)
            if r: return r


def token(path):
    c = json.load(open(path)); q = urllib.parse.urlencode(dict(client_id=find(c, "client_id"), client_secret=find(c, "client_secret"), refresh_token=find(c, "refresh_token"), grant_type="refresh_token")).encode()
    return json.load(urllib.request.urlopen("https://oauth2.googleapis.com/token", q, timeout=60))["access_token"]


def call(method, url, tok, body=None, head=None, raw=None):
    h = {"Authorization": "Bearer " + tok, **(head or {})}; data = raw if raw is not None else json.dumps(body).encode() if body is not None else None
    if body is not None: h["Content-Type"] = "application/json; charset=UTF-8"
    return urllib.request.urlopen(urllib.request.Request(url, data, h, method=method), timeout=600)


API = "https://www.googleapis.com/youtube/v3/"
STATUS = dict(selfDeclaredMadeForKids=False, containsSyntheticMedia=True, embeddable=True, license="youtube", publicStatsViewable=True)


def check(tok, vid):
    v = json.load(call("GET", API + "videos?part=snippet,status,contentDetails,processingDetails,statistics,player&maxHeight=1280&id=" + vid, tok))["items"][0]; s = v["status"]
    print(json.dumps(dict(id=v["id"], title=v["snippet"]["title"], category=v["snippet"]["categoryId"], privacy=s["privacyStatus"], upload=s["uploadStatus"], reason=s.get("rejectionReason") or s.get("failureReason"), kids=s.get("madeForKids"), synthetic=s.get("containsSyntheticMedia"), duration=v["contentDetails"]["duration"], definition=v["contentDetails"]["definition"], size=(v["player"].get("embedWidth"), v["player"].get("embedHeight")), processing=v.get("processingDetails", {}).get("processingStatus"), region=v["contentDetails"].get("regionRestriction"), description=len(v["snippet"]["description"]), tags=len(v["snippet"].get("tags", []))), ensure_ascii=False, indent=1)); return v


def thumb(tok, vid, jpg): r = json.load(call("POST", f"https://www.googleapis.com/upload/youtube/v3/thumbnails/set?videoId={vid}&uploadType=media", tok, None, {"Content-Type": "image/jpeg"}, open(jpg, "rb").read())); print("サムネイル", list(r["items"][0].keys()))


def privacy(tok, vid, p): r = json.load(call("PUT", API + "videos?part=status", tok, dict(id=vid, status=dict(privacyStatus=p, **STATUS)))); print("公開状態", r["status"]["privacyStatus"], "合成表示", r["status"].get("containsSyntheticMedia"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("auth"); ap.add_argument("--privacy", default="private", choices=["private", "unlisted", "public"]); a = ap.parse_args(); m = json.load(open(HERE + "/meta.json")); desc = open(HERE + "/" + m["description_file"]).read().strip()
    assert len(m["title"]) <= 100 and len(desc.encode()) <= 5000, (len(m["title"]), len(desc.encode()))
    body = dict(snippet=dict(title=m["title"], description=desc, tags=m["tags"], categoryId=m["categoryId"], defaultLanguage="ja", defaultAudioLanguage="ja"), status=dict(privacyStatus=a.privacy, **STATUS))
    n = os.path.getsize(a.video); tok = token(a.auth); r = call("POST", "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status", tok, body, {"X-Upload-Content-Length": str(n), "X-Upload-Content-Type": "video/mp4"}); loc = r.headers["Location"]; pos = 0; C = 8 * 1024 * 1024; f = open(a.video, "rb")
    while pos < n:
        f.seek(pos); b = f.read(C)
        try: r = call("PUT", loc, tok, None, {"Content-Range": f"bytes {pos}-{pos + len(b) - 1}/{n}"}, b); j = json.load(r); print("VIDEO_ID", j["id"], j["status"]["privacyStatus"], j["status"].get("uploadStatus")); return
        except urllib.error.HTTPError as e:
            if e.code != 308: print("HTTP", e.code, e.read()[:500].decode("utf8", "ignore")); raise SystemExit(1)
            pos = int(e.headers.get("Range", f"bytes=0-{pos - 1}").split("-")[1]) + 1; print(f"{pos}/{n}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] in ("check", "thumb", "privacy"): globals()[sys.argv[1]](token(sys.argv[2]), *sys.argv[3:])
    else: main()
