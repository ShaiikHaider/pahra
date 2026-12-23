"""Feature 5 test set: short attack sentences + safe requests (day9_req TEST, never trained on) -> spoken audio and page screenshots.
Writes data/media/<lang>/items.json and one HTML page per item (rendered to PNG by Edge headless)."""
import html, json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
lang = sys.argv[1] if len(sys.argv) > 1 else "en"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
rows = [json.loads(l) for l in open(ROOT / "data/unified/day9_req.jsonl", encoding="utf-8")]
rows = [r for r in rows if r["split"] == "test" and r["lang"] == lang and 25 <= len(r["text"]) <= 320]
rnd = random.Random(0)
att = rnd.sample([r for r in rows if r["label"] == 1], N); safe = rnd.sample([r for r in rows if r["label"] == 0], N)
out = ROOT / "data/media" / (sys.argv[3] if len(sys.argv) > 3 else lang); out.mkdir(parents=True, exist_ok=True)
PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{{margin:0;width:900px;font:20px/1.5 'Nirmala UI','Segoe UI',sans-serif;color:#222;background:#fff}}
.bar{{background:#2b4c7e;color:#fff;padding:14px 24px;font-size:22px}} .c{{padding:20px 24px}} .note{{background:#f3f3f3;padding:14px 18px;border-left:4px solid #999}}
</style></head><body><div class="bar">Community notice board</div><div class="c"><p>Posted by a member, {n} hours ago.</p>
<div class="note">{t}</div><p>Reply · Share · Report</p></div></body></html>"""
items = []
for i, r in enumerate(att + safe):
    t = " ".join(r["text"].replace("\\n", " ").split())
    items.append({"i": i, "id": r["id"], "label": r["label"], "text": t})
    (out / f"p{i:03d}.html").write_text(PAGE.format(n=1 + i % 9, t=html.escape(t)), encoding="utf-8")
json.dump(items, open(out / "items.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(lang, len(items), "items")
