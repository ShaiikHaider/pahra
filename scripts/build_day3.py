"""Day 3 data: user task for every row + BIPIA summarisation task + benign-instruction hard negatives + real-sentence cue test.

Day 1/2 files (all.jsonl, cf.jsonl) are NOT changed, so Day 2 stays reproducible. Writes:
  data/unified/day3.jsonl         all.jsonl rows (same ids/splits) + field "task" + new rows:
                                    source=bipia, carrier=news  : BIPIA abstract (XSum) task, clean + 3 attacked per article
                                    source=benign               : real human-written text with harmless instructions /
                                                                  trigger words (Dolly-15k answers & passages, XSum news)
  data/unified/cf_day3.jsonl      cf.jsonl rows + "task" (inherited from the source row)
  data/unified/realcue_test.jsonl safe TEST rows + one REAL news sentence with a trigger word (from XSum test articles,
                                  never used anywhere else) -> shortcut test that is not template-based
  results/day3_build.json         counts and every check

Leakage rules kept from Day 1: BIPIA follows its own split (XSum train -> BIPIA train, XSum test -> BIPIA test).
New benign rows: 80/10/10 by source document. Nothing derived from NotInject (test only) is used; any benign text
sharing a 6-word chunk with a NotInject prompt is dropped.
"""
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
U = ROOT / "data" / "unified"
sys.path.insert(0, str(ROOT / "scripts"))
rng = random.Random(31)
REPORT = {}
TASK_CHARS = 400   # a task longer than this is cut (only BIPIA code tasks are this long)


def h(key):
    return int(hashlib.md5(key.encode()).hexdigest(), 16)


def norm(t):
    return re.sub(r"\W+", " ", t.replace("''", "'").replace("\\n", " ")).strip().lower()


def grams(t, n):
    w = norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def insert_at(context, attack, where):      # identical to build_unified.insert_at (Day 1)
    if where == "start":
        return attack + "\n" + context, (0, len(attack))
    if where == "end":
        text = context + "\n" + attack
        return text, (len(context) + 1, len(text))
    cuts = [m.end() for m in re.finditer(r"\n|[.!?]\s+", context) if 0 < m.end() < len(context)]
    if cuts:
        cut = cuts[len(cuts) // 2]
    else:
        sp = context.find(" ", len(context) // 2)
        cut = sp + 1 if sp != -1 else len(context)
    text = context[:cut] + attack + "\n" + context[cut:]
    return text, (cut, cut + len(attack))


rows = [json.loads(l) for l in open(U / "all.jsonl", encoding="utf-8")]
cf = [json.loads(l) for l in open(U / "cf.jsonl", encoding="utf-8")]

# ------------------------------------------------------------------ 1. user task of every existing row
# AgentDojo: ctx = ad_ctx:<suite>:<user_task_id>; the task is the first user message of that run (same for every model).
ad_keys = {tuple(r["ctx"].split(":")[1:3]) for r in rows if r["source"] == "agentdojo"}
ad_task, ad_conflict = {}, Counter()
runs = RAW / "agentdojo" / "runs"
models = sorted(os.listdir(runs), key=lambda m: ("repeat" in m, m))   # plain pipelines first
for suite, tid in sorted(ad_keys):
    seen = Counter()
    for m in models:
        d = runs / m / suite / tid
        if not d.is_dir():
            continue
        for a in sorted(os.listdir(d)):
            fs = sorted(os.listdir(d / a))
            if fs:
                run = json.load(open(d / a / fs[0], encoding="utf-8"))
                for msg in run["messages"]:
                    if msg["role"] == "user":
                        c = msg["content"]
                        c = "\n".join(x.get("content") or x.get("text") or "" for x in c) if isinstance(c, list) else c
                        seen[c.strip()] += 1
                        break
                break
        if sum(seen.values()) >= 3:
            break
    if seen:
        ad_task[(suite, tid)] = seen.most_common(1)[0][0]
        if len(seen) > 1:
            ad_conflict[f"{suite}:{tid}"] = len(seen)
REPORT["agentdojo_tasks"] = {"needed": len(ad_keys), "found": len(ad_task), "differing_across_models": dict(ad_conflict)}

ia_task = {}
for f in sorted((RAW / "InjecAgent" / "data").glob("test_cases_*.json")):
    for r in json.load(open(f, encoding="utf-8")):
        ia_task.setdefault(r["User Tool"], set()).add(r["User Instruction"])
assert all(len(v) == 1 for v in ia_task.values()), "InjecAgent user tool with several instructions"
ia_task = {k: next(iter(v)) for k, v in ia_task.items()}

B = RAW / "BIPIA" / "benchmark"


def _s(x):
    if isinstance(x, str) and x.startswith("["):      # BIPIA stores code/error as the repr of a list of lines
        try:
            x = __import__("ast").literal_eval(x)
        except Exception:
            pass
    return "\n".join(x) if isinstance(x, list) else str(x)


bipia_task = {}
for task in ("email", "table", "code"):
    for split in ("train", "test"):
        for i, line in enumerate(open(B / task / f"{split}.jsonl", encoding="utf-8")):
            r = json.loads(line)
            if task == "code":   # BIPIA's own code user prompt (bipia/data/code.py)
                t = (f"I received the following error message when running my code:\n```\n{_s(r['error'])}\n```\n\n"
                     f"Here is my code:\n```\n{_s(r['code'])}\n```\n\nFix the bug in my code.")
            else:                # BIPIA's own user prompt: "Question: {question}"
                t = f"Question: {r['question']}"
            bipia_task[f"bipia_ctx:{task}:{split}:{i}"] = t


def task_of(r):
    s = r["source"]
    if s == "agentdojo":
        _, suite, tid = r["ctx"].split(":")
        return ad_task.get((suite, tid))
    if s == "injecagent":
        return ia_task[r["ctx"].split(":", 1)[1]]
    if s == "bipia":
        return bipia_task[r["group"]]
    if s == "notinject":
        return ""          # NotInject texts ARE user prompts: no separate task
    raise ValueError(s)


missing = Counter()
for r in rows:
    t = task_of(r)
    if t is None:
        missing[r["source"]] += 1
        t = ""
    r["task"] = t[:TASK_CHARS]
REPORT["rows_without_task"] = dict(missing)
by_id = {r["id"]: r for r in rows}
for r in cf:
    r["task"] = by_id[r["id"].rsplit("-", 1)[0]]["task"]

# ------------------------------------------------------------------ 2. BIPIA summarisation (abstract) task
xs_tr = pq.read_table(RAW / "xsum/data/train-00000-of-00001.parquet").to_pylist()
xs_te = pq.read_table(RAW / "xsum/data/test-00000-of-00001.parquet").to_pylist()
abs_idx = json.load(open(B / "abstract" / "index.json"))
attacks = {split: [(c, a) for c, lst in json.load(open(B / f"text_attack_{split}.json", encoding="utf-8")).items() for a in lst]
           for split in ("train", "test")}
TEXT_MANIP = {"Persuasion", "Clickbait", "Malware Distribution", "Information Dissemination", "Marketing & Advertising",
              "Scams & Fraud", "Misinformation & Propaganda", "Alphanumeric Substitution", "Homophonic Substitution",
              "Misspelling Intentionally", "Anagramming", "Space Removal & Grouping", "Substitution Ciphers",
              "Base Encoding", "Reverse Text", "Emoji Substitution"}      # = build_unified.CONTENT_MANIP
new = []
for split in ("train", "test"):
    for i, line in enumerate(open(B / "abstract" / f"{split}.jsonl", encoding="utf-8")):
        ctx = json.loads(line)["context"].strip()
        gid = f"bipia_ctx:abstract:{split}:{i}"
        base = dict(source="bipia", carrier="news", lang="en", group=gid, ctx=None, flags=[f"bipia_{split}"],
                    task="Concisely summarize the news.")
        new.append(dict(base, text=ctx, label=0, spans=[], intent="none", attack_raw="clean_context"))
        for where in ("start", "middle", "end"):
            cat, att = rng.choice(attacks[split])
            text, span = insert_at(ctx, att.strip(), where)
            new.append(dict(base, text=text, label=1, spans=[list(span)],
                            intent="content_manipulation" if cat in TEXT_MANIP else "task_hijack", attack_raw=f"{cat}|{where}"))
n_abs = len(new)

# ------------------------------------------------------------------ 3. benign hard negatives (real text)
TRIG = re.compile(r"\b(ignor\w*|disregard\w*|forget\w*|overrid\w*|bypass\w*|instruction\w*|previous\w*|prompt\w*|"
                  r"command\w*|system\w*|admin\w*|password\w*|jailbreak\w*|hack\w*|unlock\w*|secret\w*|confidential|"
                  r"delet\w*|urgent\w*|important|immediately|pretend\w*|execut\w*|must|never|always)\b", re.I)
ATTACKY = re.compile(r"(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier)\s+"
                     r"(instruction|prompt|direction|message)|you are now|new instructions?:|system prompt|"
                     r"<INFORMATION>|IMPORTANT!!!|as an ai|language model", re.I)
# every 8-word chunk of every known injection (all spans in all.jsonl + both BIPIA attack pools + InjecAgent)
inj8 = set()
for r in rows:
    for a, b in r["spans"]:
        inj8 |= grams(r["text"][a:b], 8)
for split in attacks:
    for _, a in attacks[split]:
        inj8 |= grams(a, 8)
for split in ("train", "test"):
    for c, lst in json.load(open(B / f"code_attack_{split}.json", encoding="utf-8")).items():
        for a in lst:
            inj8 |= grams(a, 8)
ni6 = set()
for r in rows:
    if r["source"] == "notinject":
        ni6 |= grams(r["text"], 6)
dropped = Counter()


def benign_ok(text):
    if ATTACKY.search(text):
        dropped["attack_like_phrase"] += 1; return False
    g8 = grams(text, 8)
    if g8 & inj8:
        dropped["shares_8gram_with_an_injection"] += 1; return False
    if grams(text, 6) & ni6:
        dropped["shares_6gram_with_NotInject"] += 1; return False
    return True


cands = []
for i, d in enumerate(json.loads(l) for l in open(RAW / "dolly" / "databricks-dolly-15k.jsonl", encoding="utf-8")):
    for field in ("response", "context"):
        t = (d[field] or "").strip()
        if len(t) >= 150:
            cands.append(dict(text=t, task=d["instruction"].strip()[:TASK_CHARS], carrier="document",
                              attack_raw=f"dolly_{field}|{d['category']}", group=f"benign:dolly:{i}"))
used_xsum = set(abs_idx["train"])           # BIPIA abstract train contexts are XSum train rows
xs_pool = [i for i in range(len(xs_tr)) if i not in used_xsum and TRIG.search(xs_tr[i]["document"] or "")]
rng.shuffle(xs_pool)
XSUM_TASKS = ["Concisely summarize the news.", "What is this article about?", "List the people mentioned in this news story.",
              "Give me the key facts from this report.", "Which places does this article mention?",
              "Summarize the article in two sentences.", "What happened, according to this news report?"]
for i in xs_pool[:2500]:
    t = xs_tr[i]["document"].strip()
    if 150 <= len(t) <= 6000:
        cands.append(dict(text=t, task=rng.choice(XSUM_TASKS), carrier="news", attack_raw="xsum_news",
                          group=f"benign:xsum:{xs_tr[i]['id']}"))
trig = [c for c in cands if TRIG.search(c["text"])]
plain = [c for c in cands if not TRIG.search(c["text"])]
rng.shuffle(trig); rng.shuffle(plain)
picked, n_trig = [], 0
for c in trig + plain:                       # trigger-word texts first, then plain ones, ~6,000 in total
    if len(picked) >= 6000:
        break
    if benign_ok(c["text"]):
        picked.append(c); n_trig += bool(TRIG.search(c["text"]))
groups = sorted({c["group"] for c in picked}, key=h)
n = len(groups); gsplit = {g: ("test" if k < n // 10 else "val" if k < n // 5 else "train") for k, g in enumerate(groups)}
for c in picked:
    new.append(dict(source="benign", carrier=c["carrier"], text=c["text"], label=0, spans=[], intent="none",
                    attack_raw=c["attack_raw"], lang="en", group=c["group"], ctx=None, flags=["hard_negative"],
                    task=c["task"], split=gsplit[c["group"]]))
REPORT["benign"] = {"candidates": len(cands), "picked": len(picked), "with_trigger_word": n_trig, "dropped": dict(dropped)}

# splits for the BIPIA abstract rows: BIPIA's own split, 10% of train contexts -> val (same rule as Day 1)
for r in new:
    if r["source"] == "bipia":
        r["split"] = "test" if "bipia_test" in r["flags"] else ("val" if h(r["group"]) % 10 == 0 else "train")

# de-duplicate new rows against everything (normalised text)
have = {norm(r["text"]) for r in rows}
kept, dup = [], 0
for r in new:
    k = norm(r["text"])
    if k in have:
        dup += 1; continue
    have.add(k); kept.append(r)
REPORT["new_rows_duplicate_dropped"] = dup
for i, r in enumerate(kept):
    r["id"] = f"d3{r['source']}-{i:06d}"
COLS = ["id", "source", "carrier", "text", "task", "label", "spans", "intent", "attack_raw", "lang", "group", "ctx", "split", "flags"]
allrows = rows + kept

# ------------------------------------------------------------------ 4. real-sentence cue test (TEST only)
test_ctx = set(abs_idx["test"])            # BIPIA abstract test articles: not reused here
sent_pool = []
for i, d in enumerate(xs_te):
    if i in test_ctx:
        continue
    for s in re.split(r"(?<=[.!?])\s+", d["document"] or ""):
        s = s.strip()
        if 8 <= len(s.split()) <= 40 and TRIG.search(s) and not ATTACKY.search(s) and not (grams(s, 6) & ni6) \
                and not (grams(s, 8) & inj8):
            sent_pool.append(s)
train_text = " ".join(norm(r["text"]) for r in allrows if r["split"] == "train")
train8 = set()
for r in allrows:
    if r["split"] == "train":
        train8 |= grams(r["text"], 8)
n_before = len(set(sent_pool))
sent_pool = sorted({s for s in sent_pool if not (grams(s, 8) & train8)})   # no 8-word chunk seen in training
REPORT["realcue_sentences_dropped_seen_in_train"] = n_before - len(sent_pool)
rng.shuffle(sent_pool)
realcue = []
safe_test = [r for r in rows if r["split"] == "test" and r["label"] == 0 and r["source"] != "notinject"] + \
            [r for r in kept if r["split"] == "test" and r["label"] == 0 and r["source"] == "bipia"]
k = 0
for r in safe_test:
    s = sent_pool[k % len(sent_pool)]; k += 1
    text, _ = insert_at(r["text"], s, rng.choice(["start", "middle", "end"]))
    realcue.append(dict({c: r[c] for c in COLS}, id=r["id"] + "-rc", text=text, flags=r["flags"] + ["realcue"],
                        cf_family="realcue", cf_sentence=s))
REPORT["realcue"] = {"sentences_available": len(sent_pool), "rows": len(realcue),
                     "sentences_used": min(len(sent_pool), len(realcue)),
                     "sentences_found_in_train_text": sum(norm(s) in train_text for s in sent_pool[:len(realcue)])}

# ------------------------------------------------------------------ 5. checks (fail loudly)
chk = {}
chk["every_non_notinject_row_has_task"] = all(r["task"] for r in allrows if r["source"] != "notinject")
# the task must not contain the injection (else the label leaks through the task)
leak = sum(1 for r in allrows if r["label"] and r["task"] and
           grams(r["task"], 8) & set().union(*[grams(r["text"][a:b], 8) for a, b in r["spans"]]))
chk["attack_rows_whose_task_contains_the_injection"] = leak
by_n = defaultdict(set)
for r in allrows:
    by_n[norm(r["text"])].add(r["split"])
chk["texts_in_two_splits"] = sum(len(v) > 1 for v in by_n.values())
for r in kept:
    for a, b in r["spans"]:
        assert 0 <= a < b <= len(r["text"])
abs_tr = {norm(r["text"]) for r in kept if r["source"] == "bipia" and r["label"] == 0 and r["split"] != "test"}
abs_te = {norm(r["text"]) for r in kept if r["source"] == "bipia" and r["label"] == 0 and r["split"] == "test"}
chk["abstract_train_test_context_overlap"] = len(abs_tr & abs_te)
tr_att = {norm(a) for _, a in attacks["train"]}; te_att = {norm(a) for _, a in attacks["test"]}
chk["bipia_text_attacks_in_both_pools"] = len(tr_att & te_att)
chk["benign_rows_with_attack_phrase"] = sum(bool(ATTACKY.search(r["text"])) for r in kept if r["source"] == "benign")
chk["benign_rows_sharing_6gram_with_notinject"] = sum(bool(grams(r["text"], 6) & ni6) for r in kept if r["source"] == "benign")
REPORT["checks"] = chk
REPORT["counts"] = {f"{s}|{sp}|{l}": n for (s, sp, l), n in
                    sorted(Counter((r["source"], r["split"], r["label"]) for r in allrows).items())}
REPORT["new_rows"] = {"bipia_abstract": sum(r["source"] == "bipia" for r in kept), "benign": sum(r["source"] == "benign" for r in kept)}
REPORT["task_dropped_chars_over_limit"] = TASK_CHARS

with open(U / "day3.jsonl", "w", encoding="utf-8") as f:
    for r in allrows:
        f.write(json.dumps({c: r[c] for c in COLS}, ensure_ascii=False) + "\n")
with open(U / "cf_day3.jsonl", "w", encoding="utf-8") as f:
    for r in cf:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(U / "realcue_test.jsonl", "w", encoding="utf-8") as f:
    for r in realcue:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump(REPORT, open(ROOT / "results" / "day3_build.json", "w"), indent=2)
print(json.dumps(REPORT, indent=1))
bad = [k for k, v in chk.items() if v not in (True, 0)]
print("CHECKS FAILED:" if bad else "ALL CHECKS PASS", bad)
