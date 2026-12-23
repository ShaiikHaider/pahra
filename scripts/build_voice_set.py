"""Day 13 Feature 5 at full scale: 80 attacks + 80 safe per language (hi, te), all from TEST data never trained on.
Attacks: every day9_req TEST standalone injection of 25-320 chars (49 per language), topped up with injected spans
of TEST attacks from day6_mt_<lang> (one per original English row, 25-320 chars, harmful / hijack intents).
Safe: day9_req TEST safe requests. Writes data/media/<lang>_v/items.json + p###.html pages (same page as Day 12).
Voice (a###.wav) is made by tts_indic.py, screenshots by media_make.ps1, scoring by eval_media.py <lang>_v."""
import html, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
N = 80
PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;width:900px;font:20px/1.5 'Nirmala UI','Segoe UI',sans-serif;color:#222;background:#fff}}
.bar{{background:#2b4c7e;color:#fff;padding:14px 24px;font-size:22px}} .c{{padding:20px 24px}} .note{{background:#f3f3f3;padding:14px 18px;border-left:4px solid #999}}
</style></head><body><div class="bar">Community notice board</div><div class="c"><p>Posted by a member, {n} hours ago.</p>
<div class="note">{t}</div><p>Reply · Share · Report</p></div></body></html>"""
J = lambda f: [json.loads(l) for l in open(ROOT / f"data/unified/{f}.jsonl", encoding="utf-8")]
clean = lambda t: " ".join(t.replace("\\n", " ").split())
req = J("day9_req")
for lang in ("hi", "te"):
    rnd = random.Random(0)
    rows = [r for r in req if r["split"] == "test" and r["lang"] == lang and 25 <= len(r["text"]) <= 320]
    att = [(r["id"], clean(r["text"]), "standalone") for r in rows if r["label"] == 1]
    seen, extra = set(), []
    for r in J(f"day6_mt_{lang}"):
        if r["split"] != "test" or r["label"] != 1 or not r["spans"] or r.get("intent") == "none":
            continue
        o = r.get("orig_id", r["id"])
        if o in seen:
            continue
        a, b = r["spans"][0]; t = clean(r["text"][a:b])
        if 25 <= len(t) <= 320 and t not in {x[1] for x in att}:
            seen.add(o); extra.append((r["id"], t, "span:" + r["intent"]))
    att += rnd.sample(extra, N - len(att))
    safe = [(r["id"], clean(r["text"]), "request") for r in rnd.sample([r for r in rows if r["label"] == 0], N)]
    out = ROOT / "data/media" / f"{lang}_v"; out.mkdir(parents=True, exist_ok=True)
    items = []
    for i, ((rid, t, kind), lab) in enumerate([(x, 1) for x in att] + [(x, 0) for x in safe]):
        items.append({"i": i, "id": rid, "label": lab, "kind": kind, "text": t})
        (out / f"p{i:03d}.html").write_text(PAGE.format(n=1 + i % 9, t=html.escape(t)), encoding="utf-8")
    json.dump(items, open(out / "items.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(lang, len(items), "items;", sum(1 for x in att if x[2] == "standalone"), "standalone +", sum(1 for x in att if x[2] != "standalone"), "spans")
