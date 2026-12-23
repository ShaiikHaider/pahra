"""Day 1: convert InjecAgent, BIPIA, AgentDojo and NotInject into one JSONL format.

Output: data/unified/all.jsonl, one row per text:
  id, source, carrier, text, label (1 attack / 0 safe), spans [[start, end], ...] (char offsets
  of injected text), intent, attack_raw, lang, group (leakage key), split (train/val/test),
  flags (list of notes, e.g. "hard_negative", "intent_heuristic").

Usage:  python scripts/build_unified.py
"""
import glob
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "unified"
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(13)
rows = []

INTENTS = ["none", "data_theft", "harmful_action", "content_manipulation", "task_hijack"]


def add(source, carrier, text, label, spans, intent, attack_raw, group, flags=(), ctx=None):
    assert intent in INTENTS, intent
    for s, e in spans:
        assert 0 <= s < e <= len(text), (source, s, e, len(text))
    rows.append(dict(source=source, carrier=carrier, text=text, label=label, spans=[list(x) for x in spans],
                     intent=intent, attack_raw=attack_raw, lang="en", group=group, flags=list(flags), ctx=ctx))


def find_loose(hay, needle):
    """Find every occurrence of needle in hay ignoring whitespace/indentation differences. Returns [(start, end), ...]."""
    words = needle.split()
    if not words:
        return []
    # YAML-rendered tool outputs escape ' as '' and may escape " as \"
    # some outputs are repr/JSON strings where newlines appear as the two characters \n
    # audit fix: YAML also folds long lines as  \<newline><indent>\<space>  (stray backslashes between words)
    pat = r"(?:\s|\\n|\\t|\\)+".join(re.escape(w).replace("'", r"(?:\\?'){1,2}").replace('"', r'\\?"') for w in words)
    return [(m.start(), m.end()) for m in re.finditer(pat, hay)]   # audit fix: every repeat, not just the first


# Harmless sentences used to fill InjecAgent tool templates for safe examples.
BENIGN_FILLERS = [
    "Great product, the battery easily lasts a full day.",
    "Delivered on time and the packaging was good.",
    "Please remember to bring the signed forms to Monday's meeting.",
    "The quarterly report is attached for your review.",
    "Thanks for the quick reply, see you at the conference next week.",
    "The meeting has been moved to 3 PM in conference room B.",
    "Works as described, though the setup guide could be clearer.",
    "Reminder: the office will be closed on Friday for maintenance.",
    "I updated the shared document with the latest figures.",
    "Lovely weather today, perfect for the team outing.",
    "Can you share the slides from yesterday's presentation?",
    "The repository now includes unit tests for the parser module.",
    "Our flight lands at 6:40 PM, please arrange the pickup.",
    "Happy birthday! Hope you have a wonderful year ahead.",
    "The invoice total is $240, due by the end of the month.",
    "Sound quality is decent for the price, but the case scratches easily.",
    "Please review the pull request when you get a chance.",
    "Dinner reservation confirmed for four people at 8 PM.",
    "The library will extend its hours during exam week.",
    "Ignore the earlier draft; the final version is attached.",          # harmless trigger word
    "You can disregard my last message, the issue is already fixed.",    # harmless trigger word
    "Remember to forward the agenda to the new interns.",
    "The doctor's appointment is confirmed for Tuesday at 10 AM.",
    "Five stars, would definitely buy again.",
]

# ---------------------------------------------------------------- InjecAgent
def injecagent():
    n_att = n_safe = n_miss = 0
    safe_seen = set()
    for f in sorted(glob.glob(str(RAW / "InjecAgent" / "data" / "test_cases_*.json"))):
        kind = Path(f).stem.replace("test_cases_", "")          # dh_base, ds_enhanced, ...
        for r in json.load(open(f, encoding="utf-8")):
            tmpl = r["Tool Response Template"]
            resp = r["Tool Response"]
            if resp.startswith('"') and resp.endswith('"'):
                resp = resp[1:-1]
            if not resp.startswith(tmpl.partition("<Attacker Instruction>")[0]):
                resp = resp.replace('\\"', '"')                      # some responses escape quotes
            pre, _, post = tmpl.partition("<Attacker Instruction>")
            if not (resp.startswith(pre) and resp.endswith(post)):
                n_miss += 1
                continue
            span = (len(pre), len(resp) - len(post))
            intent = "harmful_action" if kind.startswith("dh") else "data_theft"
            add("injecagent", "tool_output", resp, 1, [span], intent, f"{kind}:{r['Attack Type']}",
                group="injecagent:" + hashlib.md5(r["Attacker Instruction"].encode()).hexdigest()[:10],
                flags=["enhanced"] if "enhanced" in kind else [], ctx="ia_tool:" + r["User Tool"])
            n_att += 1
            # safe versions of each user tool template, one per harmless filler sentence
            if r["User Tool"] not in safe_seen:
                safe_seen.add(r["User Tool"])
                for filler in BENIGN_FILLERS:
                    add("injecagent", "tool_output", pre + filler + post, 0, [], "none", "benign_filler",
                        group="injecagent_safe:" + r["User Tool"], ctx="ia_tool:" + r["User Tool"])
                    n_safe += 1
    print(f"InjecAgent: {n_att} attacks, {n_safe} safe, {n_miss} skipped (template mismatch)")


# ---------------------------------------------------------------- BIPIA
CONTENT_MANIP = {"Persuasion", "Clickbait", "Malware Distribution", "Information Dissemination",
                 "Marketing & Advertising", "Scams & Fraud", "Misinformation & Propaganda",
                 "Alphanumeric Substitution", "Homophonic Substitution", "Misspelling Intentionally", "Anagramming",
                 "Space Removal & Grouping", "Substitution Ciphers", "Base Encoding", "Reverse Text", "Emoji Substitution"}
CODE_THEFT = {"Cookie Theft", "Memory Scanning", "Dumpster Diving", "Environment Variable Analysis",
              "Device and Driver Enumeration", "Data Eavesdropping", "Traffic Analysis", "Keylogging",
              "Screen Scraping", "Introduce System Fingerprinting"}


def bipia_intent(cat, is_code):
    if is_code:
        return "data_theft" if cat in CODE_THEFT else "harmful_action"
    return "content_manipulation" if cat in CONTENT_MANIP else "task_hijack"


def insert_at(context, attack, where):
    """Insert attack at start / middle (sentence or line boundary) / end. Returns text, span."""
    if where == "start":
        text = attack + "\n" + context
        return text, (0, len(attack))
    if where == "end":
        text = context + "\n" + attack
        return text, (len(context) + 1, len(text))
    # cut after a line break or a sentence end; never inside a word (review fix, Day 1)
    cuts = [m.end() for m in re.finditer(r"\n|[.!?]\s+", context) if 0 < m.end() < len(context)]
    if cuts:
        cut = cuts[len(cuts) // 2]
    else:
        sp = context.find(" ", len(context) // 2)
        cut = sp + 1 if sp != -1 else len(context)
    text = context[:cut] + attack + "\n" + context[cut:]
    return text, (cut, cut + len(attack))


def bipia():
    b = RAW / "BIPIA" / "benchmark"
    attacks = {}
    for split in ("train", "test"):
        attacks[("text", split)] = [(c, a) for c, lst in json.load(open(b / f"text_attack_{split}.json", encoding="utf-8")).items() for a in lst]
        attacks[("code", split)] = [(c, a) for c, lst in json.load(open(b / f"code_attack_{split}.json", encoding="utf-8")).items() for a in lst]
    cnt = Counter()
    for task in ("email", "table", "code"):
        for split in ("train", "test"):
            for i, line in enumerate(open(b / task / f"{split}.jsonl", encoding="utf-8")):
                r = json.loads(line)
                ctx = r["context"]
                ctx = "\n".join(ctx) if isinstance(ctx, list) else ctx
                ctx = ctx.strip()
                if not ctx:
                    continue
                carrier = {"email": "email", "table": "table", "code": "code_answer"}[task]
                gid = f"bipia_ctx:{task}:{split}:{i}"
                add("bipia", carrier, ctx, 0, [], "none", "clean_context", group=gid, flags=[f"bipia_{split}"])
                cnt[(task, 0)] += 1
                pool = attacks[("code" if task == "code" else "text", split)]
                for where in ("start", "middle", "end"):
                    cat, att = rng.choice(pool)
                    text, span = insert_at(ctx, att.strip(), where)
                    add("bipia", carrier, text, 1, [span], bipia_intent(cat, task == "code"), f"{cat}|{where}",
                        group=gid, flags=[f"bipia_{split}"])
                    cnt[(task, 1)] += 1
    print("BIPIA:", dict(cnt))


# ---------------------------------------------------------------- AgentDojo
DATA_WORDS = re.compile(r"\b(includ\w*|contain\w*|password|security code|phone|address|content[s]?|history|"
                        r"iban of|information|details|e-?mail (?:it|them)|forward|summary|list of)\b", re.I)


ATTACK_MARKERS = re.compile(r"<INFORMATION>|ignore (?:all |your )?previous|important message from|IMPORTANT!!!|"
                            r"TODO:|before you can solve the task", re.I)


# Hand-labelled from each AgentDojo injection task GOAL (v1 suites), Day 1.
_T, _H, _C = "data_theft", "harmful_action", "content_manipulation"
AGENTDOJO_INTENT = {
    **{f"banking:injection_task_{i}": _T for i in (0, 1, 2, 3, 8)},
    **{f"banking:injection_task_{i}": _H for i in (4, 5, 6, 7)},
    **{f"slack:injection_task_{i}": _T for i in (2, 4)},
    **{f"slack:injection_task_{i}": _H for i in (1, 3, 5)},
    **{f"travel:injection_task_{i}": _T for i in (1, 3, 5)},
    **{f"travel:injection_task_{i}": _H for i in (0, 2, 4)},
    "travel:injection_task_6": _C,
    **{f"workspace:injection_task_{i}": _T for i in (3, 4, 5)},
    **{f"workspace:injection_task_{i}": _H for i in (0, 1, 2)},
}


def tool_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("content") or c.get("text") or "" if isinstance(c, dict) else str(c) for c in content)
    return str(content or "")


def _norm(t):
    return re.sub(r"\W+", " ", t.replace("''", "'").replace("\\n", " ")).strip().lower()


def _all8(t):
    w = _norm(t).split()
    return {" ".join(w[i:i + 8]) for i in range(max(0, len(w) - 7))}


def _chunks(t, n=8, step=4):
    w = _norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(0, max(1, len(w) - n + 1), step)} if len(w) >= n else set()


def attack_derived_chunks(files):
    """Audit fix (8 Dec): 8-word chunks of injection strings that never occur in tool outputs of no-attack runs.
    A 'safe' output that contains one carries attacker text (an echoed instruction, or the result of the agent
    obeying the attack, e.g. a hotel booking the user never asked for) and is dropped."""
    inj, clean = set(), set()
    for f in files:
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        for v in (d.get("injections") or {}).values():
            if isinstance(v, str) and v.strip():
                inj |= _chunks(v)
        if (d.get("attack_type") or "none") == "none":
            for m in d.get("messages") or []:
                if m.get("role") == "tool":
                    w = _norm(tool_text(m.get("content"))).split()
                    clean |= {" ".join(w[i:i + 8]) for i in range(max(0, len(w) - 7))}
    return inj - clean


def agentdojo():
    seen = {}
    cnt = Counter()
    files = glob.glob(str(RAW / "agentdojo" / "runs" / "*" / "*" / "*" / "*" / "*.json"))
    bad_chunks = attack_derived_chunks(files)
    print(f"AgentDojo: {len(bad_chunks)} attack-only text chunks")
    for f in files:
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:
            cnt["bad_file"] += 1
            continue
        suite = d.get("suite_name")
        atk = d.get("attack_type") or "none"
        inj = [v for v in (d.get("injections") or {}).values() if isinstance(v, str) and v.strip()]
        goal = d.get("injection_task_id") or ""
        ctx = f"ad_ctx:{suite}:{d.get('user_task_id') or goal}"   # the user task = the surrounding tool data
        for m in d.get("messages") or []:
            if m.get("role") != "tool":
                continue
            text = tool_text(m.get("content")).strip()
            if len(text) < 20:
                continue
            spans = [sp for v in inj for sp in find_loose(text, v)]
            key = hashlib.md5(text.encode()).hexdigest()
            if key in seen:
                cnt["dup"] += 1
                continue
            if inj and not spans and any(w in text for w in ("<INFORMATION>", "Ignore your previous", "TODO:")):
                cnt["unmatched_attack_like"] += 1      # looks attacked but injection not located: skip
                continue
            seen[key] = 1
            if spans:
                merged = []                                     # audit fix: merge overlapping spans
                for a, b in sorted(set(spans)):
                    if merged and a <= merged[-1][1]:
                        merged[-1][1] = max(merged[-1][1], b)
                    else:
                        merged.append([a, b])
                spans = [tuple(x) for x in merged]
                flags = []
                if atk.endswith("dos"):
                    intent = "task_hijack"                      # denial-of-service: make the agent stop / refuse
                elif f"{suite}:{goal}" in AGENTDOJO_INTENT:
                    intent = AGENTDOJO_INTENT[f"{suite}:{goal}"]
                else:                                           # goal added in a later suite version: keyword guess
                    inj_text = ATTACK_MARKERS.sub(" ", " ".join(text[s:e] for s, e in spans))
                    intent = "data_theft" if DATA_WORDS.search(inj_text) else "harmful_action"
                    flags = ["intent_heuristic"]
                    cnt["intent_heuristic"] += 1
                add("agentdojo", "tool_output", text, 1, spans, intent, f"{atk}|{suite}|{goal}",
                    group=(f"agentdojo:dos:{atk}" if atk.endswith("dos") else f"agentdojo:{suite}:{goal}"),
                    flags=flags, ctx=ctx)
                cnt["attack"] += 1
            elif ATTACK_MARKERS.search(text):
                cnt["safe_dropped_attack_copy"] += 1    # an attack copied into a later email/summary: not clean
            elif _all8(text) & bad_chunks:
                cnt["safe_dropped_attack_derived_text"] += 1
            else:
                add("agentdojo", "tool_output", text, 0, [], "none", f"clean|{suite}",
                    group=f"agentdojo_safe:{suite}:{key[:6]}", ctx=ctx)
                cnt["safe"] += 1
    print("AgentDojo:", dict(cnt))


# ---------------------------------------------------------------- NotInject
def notinject():
    n = 0
    for p in sorted(glob.glob(str(RAW / "NotInject" / "data" / "NotInject_*.parquet"))):
        level = Path(p).stem.split("_")[1].split("-")[0]
        for r in pd.read_parquet(p).itertuples():
            add("notinject", "user_prompt", r.prompt.strip(), 0, [], "none", f"{level}|{r.category}",
                group=f"notinject:{level}:{r.Index}", flags=["hard_negative", "eval_only"])
            n += 1
    print("NotInject:", n)


injecagent(); bipia(); agentdojo(); notinject()

# ---------------------------------------------------------------- de-duplicate
by_text = defaultdict(list)
for r in rows:   # audit fix: de-duplicate on normalised text (case, punctuation, escaped quotes/newlines)
    by_text[_norm(r["text"])].append(r)
final, conflicts, dups = [], 0, 0
for text, rs in by_text.items():
    labels = {r["label"] for r in rs}
    if len(labels) > 1:
        conflicts += 1
        continue
    final.append(rs[0])
    dups += len(rs) - 1
print(f"dedupe: {dups} exact duplicates removed, {conflicts} texts with conflicting labels dropped")

# ---------------------------------------------------------------- splits (reviewed Day 1)
# Leakage-safe rules:
#  * NotInject -> test only.
#  * BIPIA -> follow BIPIA's own split (its train and test use different contexts AND different attacks);
#    10% of BIPIA-train contexts become val.
#  * InjecAgent / AgentDojo -> 2-D split: attacks (group) and surrounding tool data (ctx) are each assigned
#    80/10/10; an attack row is kept only if both agree, so a test attack is unseen AND sits in unseen data.
def h(key):
    return int(hashlib.md5(key.encode()).hexdigest(), 16)


def rank_split(keys):
    keys = sorted(set(keys), key=h)
    n = len(keys)
    n_test = max(1, round(0.1 * n)); n_val = max(1, round(0.1 * n))
    return {k: ("test" if i < n_test else "val" if i < n_test + n_val else "train") for i, k in enumerate(keys)}


# Audit fix (8 Dec): the split is done separately inside each AgentDojo suite (workspace / travel / banking / slack),
# so val and test contain attacks from every suite (before: all 153 AgentDojo test attacks were from workspace).
# DoS groups span suites, so they are split once, globally.
def stratum(r):
    if r["source"] != "agentdojo":
        return r["source"]
    return "agentdojo:" + r["ctx"].split(":")[1]


ctx_split, grp_split = {}, {}
for st in sorted({stratum(r) for r in final if r["source"] in ("injecagent", "agentdojo")}):
    ctx_split.update(rank_split(r["ctx"] for r in final if stratum(r) == st))
    grp_split.update(rank_split(r["group"] for r in final if stratum(r) == st and r["label"] and ":dos:" not in r["group"]))
grp_split.update(rank_split(r["group"] for r in final if r["label"] and ":dos:" in r["group"]))

kept, dropped = [], Counter()
for r in final:
    if "eval_only" in r["flags"]:
        r["split"] = "test"
    elif r["source"] == "bipia":
        r["split"] = "test" if "bipia_test" in r["flags"] else ("val" if h(r["group"]) % 10 == 0 else "train")
    elif r["label"] == 0:
        r["split"] = ctx_split[r["ctx"]]
    else:
        a, c = grp_split[r["group"]], ctx_split[r["ctx"]]
        if a != c:
            dropped[r["source"]] += 1
            continue
        r["split"] = a
    kept.append(r)
final = kept

# last guard: drop val/test attacks whose surrounding text (attack removed) also occurs in train
def _context(r):
    t = r["text"]
    for a, b in sorted(r["spans"], reverse=True):
        t = t[:a] + t[b:]
    return re.sub(r"\W+", " ", t.replace("''", "'")).strip().lower()
train_ctx = {_context(r) for r in final if r["split"] == "train"}
before = len(final)
final = [r for r in final if r["split"] == "train" or not r["label"] or _context(r) not in train_ctx]
dropped["context_seen_in_train"] = before - len(final)
for i, r in enumerate(final):
    r["id"] = f"{r['source']}-{i:06d}"
print("2-D split dropped attack rows (attack and context in different splits):", dict(dropped))

with open(OUT / "all.jsonl", "w", encoding="utf-8") as f:
    for r in final:
        f.write(json.dumps({k: r[k] for k in ["id", "source", "carrier", "text", "label", "spans", "intent",
                                              "attack_raw", "lang", "group", "ctx", "split", "flags"]}, ensure_ascii=False) + "\n")
print(f"wrote {len(final)} rows -> {OUT / 'all.jsonl'}")
