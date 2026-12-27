"""YouTube Data API v3 で動画を上げる (再開可能アップロード)。
使い方: python upload.py <動画.mp4> <認証JSON> [--privacy private|unlisted|public]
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


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("video"); ap.add_argument("auth"); ap.add_argument("--privacy", default="private", choices=["private", "unlisted", "public"]); a = ap.parse_args(); m = json.load(open(HERE + "/meta.json")); desc = open(HERE + "/" + m["description_file"]).read().strip()
    assert len(m["title"]) <= 100 and len(desc.encode()) <= 5000, (len(m["title"]), len(desc.encode()))
    body = dict(snippet=dict(title=m["title"], description=desc, tags=m["tags"], categoryId=m["categoryId"], defaultLanguage="ja", defaultAudioLanguage="ja"), status=dict(privacyStatus=a.privacy, selfDeclaredMadeForKids=False, containsSyntheticMedia=True, embeddable=True, license="youtube"))
    n = os.path.getsize(a.video); tok = token(a.auth); r = call("POST", "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status", tok, body, {"X-Upload-Content-Length": str(n), "X-Upload-Content-Type": "video/mp4"}); loc = r.headers["Location"]; pos = 0; C = 8 * 1024 * 1024; f = open(a.video, "rb")
    while pos < n:
        f.seek(pos); b = f.read(C)
        try: r = call("PUT", loc, tok, None, {"Content-Range": f"bytes {pos}-{pos + len(b) - 1}/{n}"}, b); j = json.load(r); print("VIDEO_ID", j["id"], j["status"]["privacyStatus"], j["status"].get("uploadStatus")); return
        except urllib.error.HTTPError as e:
            if e.code != 308: print("HTTP", e.code, e.read()[:500].decode("utf8", "ignore")); raise SystemExit(1)
            pos = int(e.headers.get("Range", f"bytes=0-{pos - 1}").split("-")[1]) + 1; print(f"{pos}/{n}", flush=True)


if __name__ == "__main__": main()
