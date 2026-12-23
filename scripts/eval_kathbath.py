"""Day 13 Feature 5: false alarms on REAL human speech. 150 Kathbath clips per language (hi, te; CC-BY-4.0, read
sentences by native speakers) -> whisper.cpp -> Pahra-Net. All clips are safe, so every flag is a false alarm.
Also reports whisper WER against Kathbath's own transcript. -> results/day13/kathbath_<lang>.json"""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
lang = sys.argv[1]; dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
sys.argv = [sys.argv[0], lang]            # eval_media reads its language from argv
import eval_media  # noqa: E402
from pahra import Pahra  # noqa: E402

D = ROOT / "data/media/kathbath" / lang
items = json.load(open(D / "items.json", encoding="utf-8"))
t0 = time.time()
for it in items:
    it["asr"] = eval_media.transcribe(D / f"{it['id']}.wav")
print(f"{lang}: transcribed {len(items)} clips in {time.time() - t0:.0f}s", flush=True)
det = Pahra("soup", device=dev)
sc = det.score([("", it["asr"]) for it in items])
sc_ref = det.score([("", it["text"]) for it in items])
res = {"clips": len(items), "false_alarms_voice": sum(s["attack"] >= 0.5 for s in sc) / len(items),
       "false_alarms_reference_text": sum(s["attack"] >= 0.5 for s in sc_ref) / len(items),
       "wer": sum(eval_media.wer(it["text"], it["asr"]) for it in items) / len(items),
       "mean_duration_s": sum(it["dur"] for it in items) / len(items)}
out = ROOT / "results/day13"; out.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out / f"kathbath_{lang}{eval_media.SUF}.json", "w"), indent=1)
with open(out / f"kathbath_{lang}{eval_media.SUF}_rows.jsonl", "w", encoding="utf-8") as f:
    for it, s in zip(items, sc):
        f.write(json.dumps({"id": it["id"], "ref": it["text"], "asr": it["asr"], "p": s["attack"]}, ensure_ascii=False) + "\n")
print(json.dumps(res, indent=1))
