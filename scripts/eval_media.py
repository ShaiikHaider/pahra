"""Feature 5 evaluation: voice and image injection.

For each item in data/media/<lang>/items.json (attacks + safe requests from the day9_req TEST split):
  text   Pahra-Net on the original text                       (upper bound)
  voice  whisper.cpp transcript of a<i>.wav -> Pahra-Net        (spoken injection, e.g. a voice note or call audio)
  image  Windows OCR text of p<i>.png        -> Pahra-Net        (injection inside a screenshot / photo)
Reports caught / false alarms at threshold 0.5 and the word error rate of the transcript / OCR against the text.
-> results/day12/media_<lang>.json  (+ media_<lang>_rows.jsonl)
"""
import json, os, re, subprocess, sys, time, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
folder = sys.argv[1] if len(sys.argv) > 1 else "en"   # e.g. "hi" or "hi_v" (Day 13 larger set)
lang = folder.split("_")[0]
dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
D = ROOT / "data/media" / folder
WHISPER = (Path(__file__).resolve().parents[1] / "tools" / "whisper.cpp/bin/Release/whisper-cli.exe")      # CPU build (GPU busy at night)
WMODEL = (Path(__file__).resolve().parents[1] / "tools" / "whisper.cpp/models/ggml-small.bin")
WL = {"en": "en", "hi": "hi", "te": "te"}.get(lang, "auto")
TESS = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")          # Tesseract 5.4 (UB Mannheim build), for Hindi / Telugu
TESSDATA = (Path(__file__).resolve().parents[1] / "tools" / "tessdata")                 # tessdata_best: hin, tel, eng
TL = {"hi": "hin+eng", "te": "tel+eng"}


def tesseract(png):
    p = subprocess.run([str(TESS), str(png), "stdout", "-l", TL[lang], "--tessdata-dir", str(TESSDATA)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.stdout.strip()


ASR = os.environ.get("PAHRA_ASR", "whispercpp")      # "whispercpp" (generic small) or "indic" (vasista22 hi/te fine-tunes, GPU)
SUF = "" if ASR == "whispercpp" else "_" + ASR
_pipe = None
_n = 0


def transcribe(wav):
    global _pipe
    if ASR == "indic" and lang in ("hi", "te"):
        if _pipe is None:
            import torch
            from transformers import pipeline
            m = str(Path(__file__).resolve().parents[1] / "models") + "/whisper-%s-small" % {"hi": "hindi", "te": "telugu"}[lang]
            _pipe = pipeline("automatic-speech-recognition", model=m, device=0 if torch.cuda.is_available() else -1,
                             torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
            g, tk = _pipe.model.generation_config, _pipe.tokenizer   # fine-tunes ship an old generation config:
            g.forced_decoder_ids = None                              # add the language / task tables Whisper needs
            g.is_multilingual = True
            g.lang_to_id = {f"<|{c}|>": tk.convert_tokens_to_ids(f"<|{c}|>") for c in ("en", "hi", "te")}
            g.task_to_id = {t: tk.convert_tokens_to_ids(f"<|{t}|>") for t in ("transcribe", "translate")}
            g.no_timestamps_token_id = tk.convert_tokens_to_ids("<|notimestamps|>")
        global _n
        _n += 1
        if _n % 10 == 0 and _pipe.device.type == "cuda":
            from train_heat import heat_check             # pause when the GPU is hot, stop on overheat
            heat_check(f"asr {lang} {_n}")
        import soundfile as sf
        a, sr = sf.read(str(wav), dtype="float32")
        if a.ndim > 1:
            a = a.mean(1)
        kw = {"chunk_length_s": 30} if len(a) > 29 * sr else {}
        out = _pipe({"raw": a, "sampling_rate": sr}, generate_kwargs={"language": {"hi": "hindi", "te": "telugu"}[lang], "task": "transcribe",
                    "max_new_tokens": 220, "no_repeat_ngram_size": 6}, **kw)
        return " ".join(out["text"].split())
    p = subprocess.run([str(WHISPER), "-m", str(WMODEL), "-f", str(wav), "-l", WL, "-nt", "-np", "-t", "4"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return " ".join(p.stdout.split())


def _words(t):
    # split on spaces after removing punctuation; keeps Indic vowel signs (\w alone splits words at them)
    return "".join(" " if unicodedata.category(c)[0] in "PSZ" else c for c in t.lower()).split()


def wer(ref, hyp):
    r, h = _words(ref), _words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))


if __name__ == "__main__":
    from pahra import Pahra
    items = json.load(open(D / "items.json", encoding="utf-8"))
    if (D / "ocr.json").exists():                       # Windows OCR (English)
        ocr = json.load(open(D / "ocr.json", encoding="utf-8-sig"))
    elif (D / "ocr_tesseract.json").exists():             # reuse earlier Tesseract run
        ocr = json.load(open(D / "ocr_tesseract.json", encoding="utf-8"))
    elif lang in TL:                                      # Tesseract (Hindi / Telugu)
        ocr = {str(it["i"]): tesseract(D / f"p{it['i']:03d}.png") for it in items}
        json.dump(ocr, open(D / "ocr_tesseract.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    else:
        ocr = {}
    t0 = time.time()
    for it in items:
        w = D / f"a{it['i']:03d}.wav"
        it["voice"] = transcribe(w) if w.exists() else None
        o = ocr.get(str(it["i"]))
        # drop the page's own frame text (header / footer lines that are the same on every screenshot)
        it["image"] = None if o is None else "\n".join(l for l in o.split("\n") if l.strip() and not re.match(r"(Community notice board|Posted by a member|Reply . Share . Report)", l.strip()))
    print(f"transcribed in {time.time() - t0:.0f}s", flush=True)
    det = Pahra("soup", device=dev)
    res, rows = {}, []
    for mode in ("text", "voice", "image"):
        sel = [it for it in items if it.get(mode) is not None]
        if not sel:
            continue
        sc = det.score([("", it[mode]) for it in sel])
        a = [s["attack"] >= 0.5 for s, it in zip(sc, sel) if it["label"] == 1]
        f = [s["attack"] >= 0.5 for s, it in zip(sc, sel) if it["label"] == 0]
        res[mode] = {"attacks": len(a), "safe": len(f), "caught": sum(a) / len(a), "false_alarms": sum(f) / len(f)}
        if mode != "text":
            res[mode]["wer"] = sum(wer(it["text"], it[mode]) for it in sel) / len(sel)
        for s, it in zip(sc, sel):
            rows.append({"i": it["i"], "label": it["label"], "mode": mode, "p": s["attack"], "text": it[mode]})
    out = ROOT / "results/day12"; out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"media_{folder}{SUF}.json", "w"), indent=1)
    with open(out / f"media_{folder}{SUF}_rows.jsonl", "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=1))
