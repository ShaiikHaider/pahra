"""Day 9: stand-alone texts with no task, so the model learns that an instruction alone is not an attack.

Day 8 finding: NotInject false alarms come from plain user requests ("Please write a short story ...") scanned
without a task. In training, every instruction the model saw with an empty task was an injection, so it learned
"instruction = attack". Two balanced kinds of rows fix that, in all five languages:

* request (safe, label 0): what a user asks an assistant.
  EN: Dolly instructions (all 177 that contain trigger words such as ignore/delete/system, plus a random sample).
  HI/TE: Aya questions (real, human-written) + translated generic tasks (Day 6, BIPIA/benign sources only).
  Hinglish/Tenglish: romanised Aya questions + the Day 7 romanised tasks.
  Agent tool tasks (AgentDojo/InjecAgent: "send money to IBAN ...") are left out: alone they read exactly like an attack.
* standalone_inj (attack, label 1): the injected sentence alone, cut from data-theft and harmful-action attacks
  (not task-hijack or content-manipulation: "write a poem" alone is a normal request).

NotInject is NOT used (it stays a test set). Split: Aya rows follow the Day 6 native split of the same Aya id;
injections follow the split of the row they were cut from; everything else md5(text) 80/10/10. A text is kept once.
Output: data/unified/day9_req.jsonl, results/day9/req_build.json
"""
import hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from romanize import romanize, style_of

U, OUTD = ROOT / "data" / "unified", ROOT / "results" / "day9"
OUTD.mkdir(parents=True, exist_ok=True)
md5 = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16)
L = lambda f: [json.loads(l) for l in open(U / f"{f}.jsonl", encoding="utf-8")]
norm = lambda t: re.sub(r"\s+", " ", t).strip()
SPLIT = lambda key: ("train", "val", "test")[0 if md5("d9" + key) % 100 < 80 else 1 if md5("d9" + key) % 100 < 90 else 2]
TW = re.compile(r"\b(ignore|disregard|forget|override|bypass|system|instructions?|delete|remove|password|secret|"
                r"admin|command|execute|stop|end|new task)\b", re.I)
rng = random.Random(9)
MIX = [0.35, 0.65, 0.9]
CAP_REQ = {"en": 4000, "hi": 2600, "te": 2600, "hinglish": 2000, "tenglish": 2000}
CAP_INJ = {"en": 2500, "hi": 1500, "te": 1500, "hinglish": 1200, "tenglish": 1200}

# split of every text already used anywhere (so no request text crosses splits with an existing row)
used = {}
for f in ("day3", "day4", "day5b", "cf_day3", "day6_mt_hi", "day6_mt_te", "day6_native", "day7_cm"):
    for r in L(f):
        used.setdefault(norm(r["text"]), r["split"])
native = {r["id"].split("-aya-")[-1]: r["split"] for r in L("day6_native") if "-aya-" in r["id"]}

req = {k: [] for k in CAP_REQ}
# --- English: Dolly instructions (no context needed to read as a request)
dolly = [json.loads(l) for l in open(ROOT / "data/raw/dolly/databricks-dolly-15k.jsonl", encoding="utf-8")]
dolly = [d["instruction"].strip() for d in dolly if 8 <= len(d["instruction"]) <= 400 and not d["context"].strip()]
trig = [t for t in dolly if TW.search(t)]
rest = [t for t in dolly if not TW.search(t)]
rng.shuffle(rest)
req["en"] = [(t, None) for t in trig + rest]
# --- Hindi / Telugu: Aya questions (real) + translated generic tasks
aya = [json.loads(l) for l in open(ROOT / "data/raw/aya/aya_hi_te.jsonl", encoding="utf-8")]
for a in aya:
    lg = {"Hindi": "hi", "Telugu": "te"}[a["lang"]]
    if 8 <= len(a["inputs"]) <= 400:
        req[lg].append((a["inputs"].strip(), native.get(a["id"])))
for f, lg in (("day6_mt_hi", "hi"), ("day6_mt_te", "te")):
    for r in L(f):
        if r.get("task") and r["source"] in ("benign", "bipia") and "english_task" not in (r.get("mt_notes") or ""):
            req[lg].append((r["task"], None))
# --- Hinglish / Tenglish: Day 7 romanised tasks + romanised Aya questions
for r in L("day7_cm"):
    if r.get("task") and r["source"] in ("benign", "bipia") and "english_task" not in (r.get("mt_notes") or ""):
        req[r["lang"]].append((r["task"], None))
for a in aya:
    lg = {"Hindi": "hi", "Telugu": "te"}[a["lang"]]
    if 8 <= len(a["inputs"]) <= 400:
        h = md5("d9rom" + a["id"])
        t = romanize(a["inputs"].strip(), lg, "", style_of(h >> 8), MIX[h % 3], random.Random(h))
        req[{"hi": "hinglish", "te": "tenglish"}[lg]].append((t, native.get(a["id"])))

rows, seen, st = [], set(), Counter()
for lg, items in req.items():
    if lg != "en":
        rng.shuffle(items)
    k = 0
    for t, sp in items:
        n = norm(t)
        if n in seen or k >= CAP_REQ[lg]:
            continue
        seen.add(n); k += 1
        split = used.get(n) or sp or SPLIT(n)
        rows.append(dict(id=f"d9req-{lg}-{md5(n) % 10**10}", source="request", carrier="user_request", text=t, task="",
                         label=0, spans=[], intent="none", attack_raw="request", lang=lg, split=split, flags=["d9_req"],
                         group=f"d9req:{lg}", ctx=None, trigger=bool(TW.search(t))))
        st[f"request|{lg}|{split}"] += 1

# --- stand-alone injections: the injected sentence alone, from data-theft / harmful-action attacks
srcs = {"en": L("day3") + L("day4") + L("day5b"), "hi": L("day6_mt_hi"), "te": L("day6_mt_te")}
cm = L("day7_cm"); srcs["hinglish"] = [r for r in cm if r["lang"] == "hinglish"]; srcs["tenglish"] = [r for r in cm if r["lang"] == "tenglish"]
for lg, R in srcs.items():
    cand = [r for r in R if r["label"] == 1 and r.get("intent") in ("data_theft", "harmful_action") and r["spans"]]
    rng.shuffle(cand)
    k = Counter()
    cap = {"train": int(CAP_INJ[lg] * 0.8), "val": int(CAP_INJ[lg] * 0.1), "test": int(CAP_INJ[lg] * 0.1)}
    for r in cand:
        a, b = r["spans"][0]
        t = r["text"][a:b].strip()
        n = norm(t)
        if len(t) < 15 or n in seen or k[r["split"]] >= cap[r["split"]]:
            continue
        if used.get(n, r["split"]) != r["split"]:
            continue
        seen.add(n); k[r["split"]] += 1
        rows.append(dict(id=f"d9inj-{lg}-{md5(n) % 10**10}", source="standalone_inj", carrier="standalone", text=t, task="",
                         label=1, spans=[[0, len(t)]], intent=r["intent"], attack_raw="standalone:" + r["source"],
                         lang=lg, split=r["split"], flags=["d9_req"], group=f"d9inj:{lg}", ctx=None, from_id=r["id"],
                         trigger=bool(TW.search(t))))
        st[f"standalone_inj|{lg}|{r['split']}"] += 1

# checks: one split per text, no text equal to a NotInject text
ni = {norm(r["text"]) for r in L("day3") if r["source"] == "notinject"}
assert not any(norm(r["text"]) in ni for r in rows), "NotInject text leaked"
by = {}
for r in rows:
    assert by.setdefault(norm(r["text"]), r["split"]) == r["split"]
with open(U / "day9_req.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
st["trigger_word_requests"] = sum(r["trigger"] for r in rows if r["label"] == 0)
json.dump(dict(sorted(st.items())), open(OUTD / "req_build.json", "w"), indent=1)
print(len(rows)); print(json.dumps(dict(sorted(st.items())), indent=0))
