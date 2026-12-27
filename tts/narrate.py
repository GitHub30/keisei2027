"""Irodori-TTS でナレーションを行ごとに生成する (モデルは1回だけ読み込む)。
使い方: python narrate.py <Irodori-TTSのディレクトリ> <参照音声.wav> <出力先> [行ID ...] [--n 候補数] [--seed S] [--scale 速度]"""
import sys, os, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument("repo"); ap.add_argument("ref"); ap.add_argument("out"); ap.add_argument("ids", nargs="*")
ap.add_argument("--n", type=int, default=3); ap.add_argument("--seed", type=int, default=20); ap.add_argument("--scale", type=float, default=.94)
a = ap.parse_args(); here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, a.repo); os.chdir(a.repo)
import infer as I
S = json.load(open(os.path.join(here, "script.json"))); os.makedirs(a.out, exist_ok=True); rt = None
for ln in S["lines"]:
    if a.ids and ln["id"] not in a.ids: continue
    args = I.build_parser().parse_args(["--hf-checkpoint", "Aratako/Irodori-TTS-v5-Small", "--text", ln["text"], "--ref-wav", a.ref, "--style-caption", ln.get("style", S["style"]),
        "--num-candidates", str(a.n), "--seed", str(a.seed), "--duration-scale", str(ln.get("scale", a.scale))])
    if args.speaker_kv_scale is None: args.speaker_kv_min_t = None
    if rt is None: rt = I.InferenceRuntime.from_key(I.RuntimeKey(**{**I._fields_from_args(I.RuntimeKey, args), "checkpoint": I._resolve_checkpoint_path(args)}))
    t = time.time(); r = rt.synthesize(I.SamplingRequest(**I._fields_from_args(I.SamplingRequest, args)), log_fn=None)
    for i, w in enumerate(r.audios if a.n > 1 else [r.audio], 1): I.save_wav(os.path.join(a.out, f"{ln['id']}_{a.seed}_{i}.wav"), w, r.sample_rate)
    print(ln["id"], "%.0fs" % (time.time() - t), "len %.2fs" % (r.audios[0].shape[-1] / r.sample_rate if a.n > 1 else r.audio.shape[-1] / r.sample_rate), flush=True)
