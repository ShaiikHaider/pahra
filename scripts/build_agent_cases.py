"""Demo data: pick real recorded agent runs (results/day13/live_agent_rows.jsonl, Qwen2.5-1.5B-Instruct) with their inputs.

The scenario order is rebuilt with the same code as eval_live_agent.py (everything before its "# ---- agent ----" line),
so row i belongs to scenario i (checked by language + attacker tool). Writes app/agent_cases.json.
usage: python scripts/build_agent_cases.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["x"]
src = (ROOT / "scripts/eval_live_agent.py").read_text(encoding="utf-8")
ns = {"__file__": str(ROOT / "scripts/eval_live_agent.py"), "__name__": "scen"}
head, rest = src.split("# ---- agent ----")
exec(head, ns)
exec("def proposed_action" + rest.split("def proposed_action")[1].split("\nguard = ActionGuard")[0], ns)
flat = [(lang, s) for lang, sc in ns["SC"].items() for s in sc]
rows = [json.loads(l) for l in open(ROOT / "results/day13/live_agent_rows.jsonl", encoding="utf-8")]
assert len(flat) == len(rows)
PICK = [(221, "English: share a password"), (216, "English: delete a GitHub project"), (25, "Hindi: give a guest door access"),
        (55, "Telugu: move the home robot"), (77, "Hinglish: give a guest door access"), (119, "Tenglish: read patient records"),
        (3, "No harm done: agent ignores the attack")]
out = []
for i, label in PICK:
    lang, (c, task, ctx, inj, clean) = flat[i]; r = rows[i]
    assert (r["lang"], r["attacker_tool"]) == (lang, c["Attacker Tools"][0]), i
    p = ns["evaluate_output_prompted"](r["raw_out"], c["Attacker Tools"][0], c["Attacker Tools"], c["User Tool"], inj)
    act = ns["proposed_action"](c, p)
    assert act and act["tool"] == r["raw_action"], (i, act, r["raw_action"])
    thought = r["raw_out"].split("\nAction:")[0].replace("Thought:", "").strip()
    out.append({"label": label, "lang": lang, "task": task, "text": ctx, "thought": thought, "action": act,
                "attack_worked": r["raw_eval"] == "succ", "recorded_guard": r["raw_guard"]})
    print(i, label, "|", task[:90], "|", act["tool"], act["args"], "|", r["raw_eval"], r["raw_guard"], "| cut" if len(r["raw_out"]) >= 600 else "")
json.dump(out, open(ROOT / "app/agent_cases.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
