"""PLATEAU 3D Tiles から押上〜京成曳舟周辺のタイルだけ取得する。"""
import json,urllib.request,urllib.parse,math,os,sys
from concurrent.futures import ThreadPoolExecutor
UA={'User-Agent':'plateau-tile-fetch/1.0'}
out=sys.argv[4] if len(sys.argv)>4 else "plateau"
def g(u): return urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=60).read()
W=[float(v) for v in sys.argv[2].split(',')]  # west,south,east,north (deg)
wr=[math.radians(v) for v in W]
def hit(bv):
    if 'region' in bv:
        w,s,e,n=bv['region'][:4]; return not(e<wr[0] or w>wr[2] or n<wr[1] or s>wr[3])
    return True
leafs=[]
def walk(t,base,depth=0):
    if not hit(t['boundingVolume']): return
    c=t.get('content'); kids=t.get('children',[])
    uri=c and (c.get('uri') or c.get('url'))
    if uri and uri.endswith('.json'):
        u=urllib.parse.urljoin(base,uri); walk(json.loads(g(u))['root'],u,depth+1); 
    elif uri and (not kids or t.get('refine','').upper()=='ADD'):
        leafs.append((urllib.parse.urljoin(base,uri),t.get('geometricError'),t['boundingVolume'].get('region')))
    for k in kids: walk(k,base,depth+1)
u=sys.argv[1]; ts=json.loads(g(u)); walk(ts['root'],u)
print(ts.get('asset'),'leaves',len(leafs)); print(leafs[:3])
d=f'{out}/{sys.argv[3]}'; os.makedirs(d,exist_ok=True)
def dl(a):
    i,(u,ge,rg)=a; p=f"{d}/{i:04d}.{u.split('.')[-1].split('?')[0]}"
    if not os.path.exists(p): open(p,'wb').write(g(u))
    return os.path.getsize(p)
with ThreadPoolExecutor(6) as ex: sz=list(ex.map(dl,enumerate(leafs)))
print('bytes',sum(sz)); json.dump(leafs,open(f'{d}/index.json','w'))
