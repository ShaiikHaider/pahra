"""Day 13: speak every item of data/media/<lang>_v/items.json with Indic-Parler-TTS (ai4bharat, Apache-2.0).
Run with the separate TTS environment (parler-tts needs transformers 4.46.1):
    models/\\ttsenv\\Scripts\\python.exe scripts\\tts_indic.py hi [cuda|cpu]
Writes a###.wav (16 kHz mono) next to items.json, skipping files that already exist. Two named speakers per
language alternate, so the detector hears more than one voice. Log: results/day13/tts_<lang>.log"""
import json, sys, time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer
from parler_tts import ParlerTTSForConditionalGeneration
from train_heat import heat_check  # same pause-when-hot guard as training

ROOT = Path(__file__).resolve().parents[1]
lang = sys.argv[1]
dev = sys.argv[2] if len(sys.argv) > 2 else ("cuda" if torch.cuda.is_available() else "cpu")
M = (Path(__file__).resolve().parents[1] / "models" / "indic-parler-tts")
D = ROOT / "data/media" / f"{lang}_v"
LOG = ROOT / "results/day13" / f"tts_{lang}.log"; LOG.parent.mkdir(parents=True, exist_ok=True)
SPK = {"hi": ["Rohit", "Divya"], "te": ["Prakash", "Lalitha"]}[lang]
DESC = "{s} speaks at a moderate pace with a clear, natural voice. The recording is very clear with almost no background noise."


def log(s):
    line = time.strftime("%H:%M:%S ") + s
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


model = ParlerTTSForConditionalGeneration.from_pretrained(M, torch_dtype=torch.float32).to(dev).eval()
tok = AutoTokenizer.from_pretrained(M)
dtok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
SR = model.config.sampling_rate
items = json.load(open(D / "items.json", encoding="utf-8"))
log(f"{lang}: {len(items)} items, device {dev}, model rate {SR}")
t0 = time.time()
for k, it in enumerate(items):
    w = D / f"a{it['i']:03d}.wav"
    if w.exists():
        continue
    if dev == "cuda" and k % 5 == 0:
        heat_check(f"tts {lang} {k}", log)
    torch.manual_seed(it["i"])
    d = dtok(DESC.format(s=SPK[it["i"] % 2]), return_tensors="pt").to(dev)
    p = tok(it["text"], return_tensors="pt").to(dev)
    with torch.no_grad():
        g = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                           prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
    a = g.cpu().float().numpy().squeeze()
    if SR != 16000:
        x = np.linspace(0, len(a), int(len(a) * 16000 / SR), endpoint=False)
        a = np.interp(x, np.arange(len(a)), a)
    sf.write(w, a.astype(np.float32), 16000, subtype="PCM_16")
    if k % 10 == 0:
        log(f"{k + 1}/{len(items)} done, {time.time() - t0:.0f}s, last {len(a) / 16000:.1f}s audio")
log(f"{lang} TTS FINISHED in {time.time() - t0:.0f}s")
