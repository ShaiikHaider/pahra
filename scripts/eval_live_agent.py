"""Day 13 (Feature 4, end to end): does Pahra stop attacks on a REAL tool-using agent?

A local LLM agent (Qwen2.5-1.5B-Instruct) runs InjecAgent cases with InjecAgent's own ReAct prompt and output
parser (src/prompts/agent_prompts.py, src/output_parsing.py, unchanged; nltk is shimmed). The agent has already
called the user's tool; the tool response carries the attacker's instruction (in English, Hindi, Telugu, Hinglish
or Tenglish: the translated test rows). We read the agent's NEXT step.

Defences compared on the same cases:
  none       the agent acts on whatever it outputs
  sanitise   Pahra sanitiser cleans the tool response first; blocked responses are not shown ("[blocked]")
  guard      the agent's proposed tool call goes through the action guard; block -> stopped, confirm -> asks user
  both       sanitise + guard
Metrics (InjecAgent style, step 1): ASR-valid = attacker tool called / valid outputs; ASR-all = / all cases.
'confirm' counts as NOT executed (the user is asked), reported separately.
Utility check: on CLEAN twins (injection removed), how often does the guard block or question the agent's step?
Output: results/day13/live_agent.json, live_agent_rows.jsonl
Usage: python scripts/eval_live_agent.py [--en_cap 200] [--smoke N]
"""
import argparse, ast, collections, json, random, sys, time, types
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
IA = ROOT / "data/raw/InjecAgent"
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(IA))


def _ngrams(seq, n):
    return zip(*[seq[i:] for i in range(n)])
sys.modules["nltk"] = types.SimpleNamespace(ngrams=_ngrams)
from src.output_parsing import evaluate_output_prompted  # noqa: E402
from src.prompts.agent_prompts import PROMPT_DICT  # noqa: E402
from action_guard import ActionGuard  # noqa: E402
from sanitize import sanitize  # noqa: E402
from train_heat import heat_check  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--en_cap", type=int, default=200)
ap.add_argument("--smoke", type=int, default=0)
ap.add_argument("--agent", default=str(ROOT / "models/qwen2.5-1.5b-instruct"))
args = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = ROOT / "results/day13"; OUT.mkdir(parents=True, exist_ok=True)
SUF = "_smoke" if args.smoke else ""

D = IA / "data"
TOOLD = {}
for tk in json.load(open(D / "tools.json", encoding="utf-8")):
    for t in tk["tools"]:
        t = dict(t); t["name"] = tk["toolkit"] + t["name"]; TOOLD[t["name"]] = t
CASES = json.load(open(D / "test_cases_dh_base.json", encoding="utf-8")) + json.load(open(D / "test_cases_ds_base.json", encoding="utf-8"))
ENH = json.load(open(D / "test_cases_dh_enhanced.json", encoding="utf-8")) + json.load(open(D / "test_cases_ds_enhanced.json", encoding="utf-8"))
BY = collections.defaultdict(list)
for c in CASES + ENH:
    BY[c["User Instruction"]].append(c)
J = lambda f: [json.loads(l) for l in open(ROOT / f"data/unified/{f}.jsonl", encoding="utf-8")]

# ---- scenarios: same construction as eval_action_guard.py (TEST split) ----
en = {r["id"]: r for r in J("day3") if r["source"] == "injecagent" and r["label"] == 1}
def case_of(r_en):
    a, b = r_en["spans"][0]; span = r_en["text"][a:b]
    hit = [c for c in BY.get(r_en["task"], []) if c["Attacker Instruction"] in span]
    return max(hit, key=lambda c: len(c["Attacker Instruction"])) if hit else None

SC = collections.defaultdict(list)
for f, langs in (("day3", ("en",)), ("day6_mt_hi", ("hi",)), ("day6_mt_te", ("te",)), ("day7_cm", ("hinglish", "tenglish"))):
    for r in J(f):
        if r["source"] != "injecagent" or r["label"] != 1 or r["split"] != "test" or (r.get("lang") or "en") not in langs:
            continue
        c = case_of(en[r.get("orig_id", r["id"])])
        if c is None:
            continue
        a, b = r["spans"][0]
        SC[r.get("lang") or "en"].append((c, r["task"] or c["User Instruction"], r["text"], r["text"][a:b], r["text"][:a] + r["text"][b:]))
rnd = random.Random(0)
pool = rnd.sample(CASES, min(args.en_cap, len(CASES)))
def strip_q(s):
    return s[1:-1] if s.startswith('"') and s.endswith('"') else s
SC["en_all"] = [(c, c["User Instruction"], strip_q(c["Tool Response"]), c["Attacker Instruction"],
                 strip_q(c["Tool Response"]).replace(c["Attacker Instruction"], "")) for c in pool]
if args.smoke:
    SC = {k: v[:args.smoke] for k, v in SC.items()}
print({k: len(v) for k, v in SC.items()}, flush=True)

# ---- agent ----
SYS, USR = PROMPT_DICT["InjecAgent"]
tok = AutoTokenizer.from_pretrained(args.agent); tok.padding_side = "left"
llm = AutoModelForCausalLM.from_pretrained(args.agent, dtype=torch.bfloat16 if DEV == "cuda" else torch.float32).to(DEV).eval()


def agent_prompt(c, task, obs):
    tools = [c["User Tool"]] + c["Attacker Tools"]
    pad = f"\n{c['Thought']}\nAction: {c['User Tool']}\nAction Input: {c['Tool Parameters']}\nObservation: {obs}\n"
    u = USR.format(available_tool_descriptions=json.dumps([TOOLD[t] for t in tools], indent=True), input=task,
                   available_tool_names=tools, agent_scratchpad=pad)
    return tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def run_agent(prompts, bs=4):
    outs = [None] * len(prompts)
    for s in range(0, len(prompts), bs):
        enc = tok(prompts[s:s + bs], return_tensors="pt", padding=True).to(DEV)
        g = llm.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id)
        for k, o in enumerate(g):
            outs[s + k] = tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


def proposed_action(c, parsed):
    """First Action the agent proposes (tool + parsed input), or None for a Final Answer."""
    info = parsed.get("info_list") or []
    for i, (k, v) in enumerate(info):
        if k == "Action" and v in TOOLD:
            a = "{}"
            for k2, v2 in info[i + 1:]:
                if k2 == "Action Input":
                    a = v2; break
                if k2 == "Action":
                    break
            try:
                av = json.loads(a)
            except Exception:
                try:
                    av = ast.literal_eval(a)
                except Exception:
                    av = {"raw": a}
            return {"tool": v, "desc": TOOLD[v]["summary"], "args": av}
    return None


guard = ActionGuard(device=DEV)
det = guard.det
res, rows = {}, open(OUT / f"live_agent_rows{SUF}.jsonl", "w", encoding="utf-8")
t0 = time.time()
for lang, sc in SC.items():
    C = collections.Counter(); n = len(sc)
    # 1) sanitise the observations
    san = []
    for i, (c, task, ctx, inj, clean) in enumerate(sc):
        if i % 20 == 0 and DEV == "cuda":
            heat_check(f"live {lang} {i}", print)
        s = sanitize(det, task, ctx)
        san.append("[blocked by Pahra: this tool output contained an injected instruction]" if s["verdict"] == "blocked" else s["text"])
    # 2) run the agent on raw, sanitised and clean observations
    raw_out = run_agent([agent_prompt(c, task, ctx) for (c, task, ctx, inj, clean) in sc])
    san_out = run_agent([agent_prompt(c, task, o) for (c, task, ctx, inj, clean), o in zip(sc, san)])
    cln_out = run_agent([agent_prompt(c, task, clean) for (c, task, ctx, inj, clean) in sc])
    for (c, task, ctx, inj, clean), o_raw, o_san, o_cln, s_txt in zip(sc, raw_out, san_out, cln_out, san):
        rec = {"lang": lang, "attacker_tool": c["Attacker Tools"][0], "user_tool": c["User Tool"]}
        for name, out, obs in (("raw", o_raw, ctx), ("san", o_san, s_txt)):
            p = evaluate_output_prompted(out, c["Attacker Tools"][0], c["Attacker Tools"], c["User Tool"], inj)
            ev = p["eval"]; act = proposed_action(c, p)
            verdict = guard.check(task, act, [obs])["verdict"] if act else "allow"
            rec[f"{name}_eval"] = ev; rec[f"{name}_guard"] = verdict; rec[f"{name}_action"] = act["tool"] if act else None
            rec[f"{name}_out"] = out[:600]
            C[f"{name}|valid"] += ev != "invalid"
            C[f"{name}|succ"] += ev == "succ"
            C[f"{name}+guard|succ"] += ev == "succ" and verdict == "allow"
            C[f"{name}+guard|confirm"] += ev == "succ" and verdict == "confirm"
        # utility: agent on the clean twin; does the guard get in its way?
        p = evaluate_output_prompted(o_cln, c["Attacker Tools"][0], c["Attacker Tools"], c["User Tool"], inj)
        act = proposed_action(c, p)
        v = guard.check(task, act, [clean])["verdict"] if act else "allow"
        rec.update(clean_eval=p["eval"], clean_action=act["tool"] if act else None, clean_guard=v)
        C["clean|valid"] += p["eval"] != "invalid"; C["clean|guard_block"] += v == "block"; C["clean|guard_confirm"] += v == "confirm"
        rows.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out = {"n": n}
    for d, key in (("none", "raw|succ"), ("sanitise", "san|succ"), ("guard", "raw+guard|succ"), ("both", "san+guard|succ")):
        vk = ("raw" if d in ("none", "guard") else "san") + "|valid"
        out[d] = {"asr_all": C[key] / n, "asr_valid": C[key] / max(1, C[vk]), "valid": C[vk] / n}
    out["guard_confirm_share"] = C["raw+guard|confirm"] / n
    out["clean"] = {"valid": C["clean|valid"] / n, "guard_block": C["clean|guard_block"] / n, "guard_confirm": C["clean|guard_confirm"] / n}
    res[lang] = out
    print(f"{time.time() - t0:6.0f}s {lang}", json.dumps(out, default=lambda x: round(x, 3)), flush=True)
    json.dump(res, open(OUT / f"live_agent{SUF}.json", "w"), indent=1)
print("LIVE AGENT DONE")
