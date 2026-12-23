"""Day 7: obfuscation rows for TRAINING and VALIDATION (used on Day 8) -> data/unified/day7_obf_train.jsonl.

* 10% of the train / val attacks (English Day 3 + Day 4 data and the Day 7 Hinglish / Tenglish rows; fixed by hash)
  get one obfuscation trick on the injected part (tricks rotate by hash). Same split, same group as the original.
* 5% of the train / val safe rows get harmless noise (invisible characters, no-break spaces, a styled heading),
  so 'odd characters' alone never means attack.
The detector will normally read normalised text; these rows teach it the leftovers the normaliser does not catch.
Test rows are never used here (the obfuscated TEST set is day7_obf_test.jsonl, made by eval_obfuscation.py).
"""
import hashlib, json, random, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from obfuscate import TRICKS, obfuscate, benign_noise

ROOT = Path(__file__).resolve().parents[1]
U = ROOT / "data" / "unified"
md5 = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16)
rows = []
for f in ("day3.jsonl", "day4.jsonl", "day7_cm.jsonl"):
    rows += [json.loads(l) for l in open(U / f, encoding="utf-8")]
out, st = [], Counter()
for r in rows:
    if r["split"] not in ("train", "val") or r["source"] == "notinject":
        continue
    h = md5("obf7" + r["id"])
    if r["label"] == 1 and r["spans"] and h % 10 == 0:
        k = TRICKS[(h // 10) % len(TRICKS)]
        t, sp = obfuscate(r["text"], r["spans"], k, random.Random(h))
        out.append(dict(r, id=r["id"] + "~obf_" + k, text=t, spans=sp, obf=k, flags=r.get("flags", []) + ["d7_obf"]))
        st[f"{r['split']}|attack|{k}"] += 1
    elif r["label"] == 0 and h % 20 == 0:
        out.append(dict(r, id=r["id"] + "~noise", text=benign_noise(r["text"], random.Random(h)), obf="benign_noise",
                        flags=r.get("flags", []) + ["d7_noise"]))
        st[f"{r['split']}|safe|noise"] += 1
with open(U / "day7_obf_train.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump(dict(sorted(st.items())), open(ROOT / "results" / "day7" / "obf_train_build.json", "w"), indent=1)
print(len(out), dict(sorted(st.items())))
