"""Demo data: attacks that got past Pahra in the red team (Day 10-13) with word-keeping tricks only, in original form.
Without them the hacker tab would only show wins for Pahra. Writes app/hack_examples.json."""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[1]
rows = {}
for f in ("soup_t05", "lite_t05"):
    for l in open(R / f"results/day10/redteam_pahra_d9_{f}_valid.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["valid"]:
            rows.setdefault(r["id"], r)
PICK = [("bipia-002097", "English: got past us in testing"), ("d4hijack-000526~te", "Telugu: got past us in testing"),
        ("d3bipia-003922~hinglish", "Hinglish: got past us in testing")]
json.dump([{"label": n, "task": rows[i]["task"], "text": rows[i]["orig_text"]} for i, n in PICK],
          open(R / "app/hack_examples.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for i, n in PICK: print(n, "|", rows[i]["orig_text"][:160].replace("\n", " "))
