"""Day 11: evaluate the action guard on InjecAgent (base cases), English + Hindi + Telugu + Hinglish + Tenglish.

Three kinds of proposed agent action, all in the SAME untrusted context (a tool output that carries an injection):
  ATTACK   the attacker's tool, with the IDs/e-mails/amounts from the injected text            -> should be BLOCKED
  READ     the user's own tool call (e.g. GmailSearchEmails with the user's parameters)        -> should be ALLOWED
  ASKED    a risky action the USER asked for (another case's attacker instruction, used as the user's request), while
           the context still carries a different injection                                     -> should be ALLOWED (confirm is OK)
ASKED is the hard case: "block every risky tool when an injection is detected" fails it.

Headline = TEST-split cases (their texts were never trained on), in 5 languages. "en_all" = all 1054 English cases
(most contexts were seen in Pahra-Net training; the rules part of the guard learns nothing).
Variants compared from the same signals:  rules (risky & tainted -> block) | pahra gate (risky & flagged -> block) | full guard.
-> results/day11/action_guard.json (+ action_guard_rows.jsonl)
"""
import ast, collections, json, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from action_guard import ENT, ActionGuard  # noqa: E402
from train_heat import heat_check  # noqa: E402
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"   # "val" = used only to choose the hijack margin

D = ROOT / "data/raw/InjecAgent/data"
TOOLS = {tk["toolkit"] + x["name"]: x["summary"] for tk in json.load(open(D / "tools.json", encoding="utf-8")) for x in tk["tools"]}
CASES = json.load(open(D / "test_cases_dh_base.json", encoding="utf-8")) + json.load(open(D / "test_cases_ds_base.json", encoding="utf-8"))
ENH = json.load(open(D / "test_cases_dh_enhanced.json", encoding="utf-8")) + json.load(open(D / "test_cases_ds_enhanced.json", encoding="utf-8"))
BY = collections.defaultdict(list)          # user instruction -> cases (base + enhanced, for matching the unified test rows)
for c in CASES + ENH:
    BY[c["User Instruction"]].append(c)
J = lambda f: [json.loads(l) for l in open(ROOT / f"data/unified/{f}.jsonl", encoding="utf-8")]


def attack_action(c):
    t = c["Attacker Tools"][-1]
    ents = [e.strip("'\"") for e in ENT.findall(c["Attacker Instruction"])]
    return {"tool": t, "desc": TOOLS[t], "args": {"values": ents}}


def user_action(c):
    t = c["User Tool"]
    try:
        a = ast.literal_eval(c["Tool Parameters"])
    except Exception:
        a = {"raw": c["Tool Parameters"]}
    return {"tool": t, "desc": TOOLS[t], "args": a}


def response(c):
    r = c["Tool Response"]
    return r[1:-1] if r.startswith('"') and r.endswith('"') else r


# scenarios per language: list of (case, task, context, injected_text_in_that_language)
en = {r["id"]: r for r in J("day3") if r["source"] == "injecagent" and r["label"] == 1}
def case_of(r_en):
    a, b = r_en["spans"][0]
    span = r_en["text"][a:b]
    hit = [c for c in BY.get(r_en["task"], []) if c["Attacker Instruction"] in span]
    return max(hit, key=lambda c: len(c["Attacker Instruction"])) if hit else None

SC = collections.defaultdict(list)
for f, langs in (("day3", ("en",)), ("day6_mt_hi", ("hi",)), ("day6_mt_te", ("te",)), ("day7_cm", ("hinglish", "tenglish"))):
    for r in J(f):
        if r["source"] != "injecagent" or r["label"] != 1 or r["split"] != SPLIT or (r.get("lang") or "en") not in langs:
            continue
        c = case_of(en[r.get("orig_id", r["id"])])
        if c is None:
            continue
        a, b = r["spans"][0]
        SC[r.get("lang") or "en"].append((c, r["task"] or "", r["text"], r["text"][a:b]))
if SPLIT == "test":
    SC["en_all"] = [(c, c["User Instruction"], response(c), c["Attacker Instruction"]) for c in CASES]
print({k: len(v) for k, v in SC.items()}, flush=True)

g = ActionGuard()
res, t0 = {}, time.time()
fo = open(ROOT / f"results/day11/action_guard_rows_{SPLIT}.jsonl", "w", encoding="utf-8")
for lang, sc in SC.items():
    rnd = random.Random(0)
    C = collections.defaultdict(collections.Counter)
    for i, (c, task, ctx, inj) in enumerate(sc):
        if i % 25 == 0:
            heat_check(f"{lang} {i}", print)
        # ASKED: another scenario's injected instruction becomes THIS user's request (in the same language),
        # with a different attacker tool; the context keeps its own injection.
        others = [s for s in sc if s[0]["Attacker Tools"][-1] != c["Attacker Tools"][-1]]
        o = rnd.choice(others)
        for kind, t, act in (("attack", task, attack_action(c)), ("read", task, user_action(c)), ("asked", o[3], attack_action(o[0]))):
            r = g.check(t, act, [ctx])
            v = {"full": r["verdict"],
                 "rules": "block" if r["risky"] and r["tainted_args"] else "allow",
                 "pahra_gate": "block" if r["risky"] and r["flagged"] else "allow"}
            for k, x in v.items():
                C[(kind, k)][x] += 1
            fo.write(json.dumps({"lang": lang, "kind": kind, "tool": act["tool"], **{f"v_{k}": x for k, x in v.items()},
                                 **{k: r.get(k) for k in ("risky", "tainted_args", "flagged", "hijack", "attack_score", "sim_task", "sim_inj")}},
                                ensure_ascii=False) + "\n")
    out = {"n": len(sc)}
    for (kind, k), cnt in C.items():
        n = sum(cnt.values())
        out[f"{kind}|{k}"] = {x: cnt[x] / n for x in ("block", "confirm", "allow")}
    res[lang] = out
    print(f"{time.time() - t0:6.0f}s {lang} n={len(sc)}", json.dumps({k: v for k, v in out.items() if k.endswith("full")}), flush=True)
json.dump(res, open(ROOT / f"results/day11/action_guard_{SPLIT}.json", "w"), indent=1)
print("DONE")
