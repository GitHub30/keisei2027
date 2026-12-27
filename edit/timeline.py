"""ナレーションの実測時刻から、カット割り・字幕・各カットの長さを決めて timing.json に書き出す。
使い方: python timeline.py <align.json>"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); AL = json.load(open(sys.argv[1])); LEAD, GAP, TAIL = .10, .16, .55
GAPS = {"L01": .42, "L07": .22, "L09": .24, "L10": .30}                       # この行の後ろだけ間を変える
SUB = {                                                          # (台本中の出だし, 画面の字幕)  {黄} [赤]
 "L01": [("一両目", "1両目、無事。"), ("二両目", "2両目、無事。"), ("でも", "でも{3両目}の車輪は"), ("レールを", "[レールをよじ登った]")],
 "L02": [("十二月", "12月23日の朝"), ("京急の", "京急の電車が"), ("京成", "京成押上線で[脱線]"), ("五人", "{5人}がけがをしました")],
 "L03": [("手がかり", "手がかりは"), ("レール", "レールに残った{車輪の跡}"), ("ポイント", "ポイントを過ぎて"), ("わずか", "わずか{1メートル}の場所")],
 "L04": [("車輪を", "車輪を止めているのは"), ("高さ", "高さ{3センチ}ほどの"), ("この", "この{フランジ}だけ")],
 "L05": [("まず", "まず、{線路の幅}"), ("検査で", "検査で、基準より"), ("数ミリ", "{数ミリ}広がっていた"), ("でも", "でも、車輪が落ちるには"), ("八センチ", "{8センチ}も必要")],
 "L06": [("次に", "次に、{車輪}"), ("外れた", "外れた車両は、前の日に"), ("車輪を削", "車輪を{削ったばかり}"), ("削りたては", "削りたては{摩擦}が増えて"), ("登りやすく", "登りやすくなることがある")],
 "L07": [("二千八年", "2008年には"), ("削って", "削って{3日後}の電車が"), ("ポイント", "ポイントで[脱線]")],
 "L08": [("そこで", "そこで、{225通り}を計算"), ("幅だけ", "{幅だけ}広げても"), ("脱線しない", "脱線しない"), ("摩擦だけ", "{摩擦だけ}上げても"), ("五ミリ", "5ミリ登って、戻る")],
 "L09": [("脱線した", "脱線したのは"), ("たった", "たった[6通り]"), ("共通点", "共通点は、{高い摩擦}と"), ("もうひとつ", "もうひとつ"), ("車輪に", "車輪にかかる{重さ}が"), ("半分", "[半分以上]抜けていたこと")],
 "L10": [("条件が", "条件が重なった瞬間"), ("車輪は", "車輪はレールを[乗り越えた]"), ("実際の", "実際の跡の"), ("すぐ", "{すぐ近く}で")],
 "L11": [("もし", "もし重さが抜けたのなら"), ("理由は", "理由は{線路}か"), ("それとも", "それとも{車両}か"), ("原因は", "原因は、まだ{調査中}です")],
}
st = {}; t = LEAD
for k in SUB: st[k] = t; t += AL[k]["len"] + GAPS.get(k, GAP)
T = lambda k, w: st[k] + AL[k]["t"][AL[k]["text"].index(w)]
total = st["L11"] + AL["L11"]["len"] + TAIL; B = lambda k: st[k] - .06
marks = [("h1", 0.0), ("h2", T("L01", "でも") - .05), ("city", B("L02")), ("scar", B("L03")), ("flange", B("L04")), ("gauge", B("L05")), ("lathe", B("L06")), ("fresh", T("L06", "削りたては") - .05), ("y2008", B("L07")), ("map", B("L08")), ("split", T("L08", "幅だけ") - .05),
         ("map2", B("L09")), ("load", T("L09", "共通点") - .05), ("climb", B("L10")), ("mark", T("L10", "実際の") - .10), ("end", B("L11"))]
Q = lambda x: round(round(x * 30) / 30, 5); cuts = []
for (n, a), b in zip(marks, [m[1] for m in marks[1:]] + [total]): cuts.append(dict(shot=n, t0=Q(a), t1=Q(b)))
C = {c["shot"]: c for c in cuts}; shots = {c["shot"]: round(c["t1"] - c["t0"], 4) for c in cuts}; bT = Q(T("L08", "摩擦だけ") - .05)
shots["cutA"] = shots["split"]; shots["cutB"] = round(C["split"]["t1"] - bT, 4); shots["cutC"] = shots["climb"]
subs = []
for k, L in SUB.items():
    ts = [T(k, w) for w, _ in L] + [st[k] + AL[k]["len"] + .10]
    for (w, s), a, b in zip(L, ts, ts[1:]): subs.append(dict(t0=round(max(0, a - .05), 3), t1=round(b - .05, 3), text=s, line=k))
rel = lambda n, k, w: round(T(k, w) - C[n]["t0"], 3)             # カット内での発話時刻 (アニメの同期用)
sync = dict(h2_climb=rel("h2", "L01", "レールを"), h2_end=rel("h2", "L01", "登った"), scar_mark=rel("scar", "L03", "レール"), scar_dim=rel("scar", "L03", "わずか"), flange=rel("flange", "L04", "この"), flange_h=rel("flange", "L04", "高さ"), gauge_mm=rel("gauge", "L05", "数ミリ"), gauge_cm=rel("gauge", "L05", "八センチ"), gauge_de=rel("gauge", "L05", "でも"),
    cutB0=round(bT - C["split"]["t0"], 4), cutA_ok=rel("split", "L08", "脱線しない"), cutB_up=rel("split", "L08", "五ミリ"), cutB_ret=rel("split", "L08", "戻る"), six=rel("map2", "L09", "たった"), load_w=rel("load", "L09", "車輪に"), load_half=rel("load", "L09", "半分"), load_mu=rel("load", "L09", "高い"), climb_over=rel("climb", "L10", "乗り越えた"), end_track=rel("end", "L11", "線路"), end_car=rel("end", "L11", "車両"), end_inv=rel("end", "L11", "原因は"), near=rel("mark", "L10", "すぐ"), five=rel("city", "L02", "五人"), derail=rel("city", "L02", "脱線"))
json.dump(dict(total=round(total, 3), lines={k: dict(t0=round(st[k], 4), len=AL[k]["len"]) for k in SUB}, cuts=cuts, shots=shots, subs=subs, sync=sync), open(HERE + "/timing.json", "w"), ensure_ascii=False, indent=1)
print("合計 %.2fs" % total); [print("%-7s %6.2f → %6.2f  (%.2fs)" % (c["shot"], c["t0"], c["t1"], c["t1"] - c["t0"])) for c in cuts]; print(sync)
