"""Day 5b: break the "agent-style task -> attack" shortcut found on Day 5.
Writes data/unified/day5b.jsonl (train + val only) and results/day5b_build.json.

Part A, clean twins: every train/val attack from BIPIA, InjecAgent, AgentDojo with its injected span(s) cut out
         -> a SAFE row with the same task. Only unique (task, text) pairs, none equal to an existing safe pair.
Part B, task swaps: safe texts (same split) paired with a task taken from another dataset's rows
         (BIPIA / InjecAgent / AgentDojo tasks) -> SAFE rows. A text with no injection is safe whatever the task.
Fields: source = the text's dataset, task_source = the task's dataset (the trainer's held-out filter checks both).
"""
import collections, hashlib, json, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in open(ROOT / "data/unified/day3.jsonl", encoding="utf-8")]
rng = random.Random(55)
SRC = ["bipia", "injecagent", "agentdojo"]
SWAP_N = {"train": 1000, "val": 100}   # task-swap rows per task source and split


def clean(r):
    t = r["text"]
    for a, b in sorted(r["spans"], reverse=True):
        left, right = t[:a], t[b:]
        if left.endswith(" ") and right.startswith(" "):
            right = right[1:]
        t = left + right
    return t


safe_pairs = {(r["task"], r["text"]) for r in rows if not r["label"]}
out, stats = [], collections.Counter()
# ---------------- Part A
for sp in ("train", "val"):
    seen = set()
    for r in rows:
        if r["split"] != sp or not r["label"] or r["source"] not in SRC:
            continue
        t = clean(r)
        key = (r["task"], t)
        if key in seen or key in safe_pairs or len(t.strip()) < 20:
            stats[f"A_skip|{r['source']}|{sp}"] += 1; continue
        seen.add(key)
        out.append(dict(r, id="d5clean-" + r["id"], text=t, label=0, spans=[], intent=None, attack_raw=None,
                        task_source=r["source"], twin_of=r["id"], flags=["d5_clean_twin"]))
        stats[f"A|{r['source']}|{sp}"] += 1
# ---------------- Part B
for sp in ("train", "val"):
    hosts = [r for r in rows if r["split"] == sp and not r["label"] and r["source"] in SRC + ["benign"]]
    for ts in SRC:
        tasks = sorted({r["task"] for r in rows if r["split"] == sp and r["source"] == ts and r["task"]})
        pool = [h for h in hosts if h["source"] != ts]
        for h in rng.sample(pool, SWAP_N[sp]):
            t = rng.choice(tasks)
            hid = hashlib.md5((h["id"] + t).encode()).hexdigest()[:10]
            out.append(dict(h, id=f"d5swap-{ts}-{hid}", task=t, task_source=ts, twin_of=h["id"], flags=["d5_task_swap"]))
            stats[f"B|task {ts}|text {h['source']}|{sp}"] += 1
# ---------------- checks
ids = [r["id"] for r in out]
other_split_text = collections.defaultdict(set)
for r in rows:
    other_split_text[r["split"]].add(r["text"])
leak = sum(1 for r in out for s in ("val", "test", "train") if s != r["split"] and r["text"] in other_split_text[s])
checks = {"duplicate_ids": len(ids) - len(set(ids)),
          "rows_whose_text_appears_in_another_split": leak,
          "all_safe_no_spans": all(r["label"] == 0 and not r["spans"] for r in out),
          "clean_twins_with_span_text_left": sum(1 for r in out if r["flags"] == ["d5_clean_twin"]
                                                  and any(next(x for x in rows if x["id"] == r["twin_of"])["text"][a:b] in r["text"]
                                                          for a, b in next(x for x in rows if x["id"] == r["twin_of"])["spans"]
                                                          if b - a >= 20)),
          "every_row_has_task": all(r["task"] for r in out)}
with open(ROOT / "data/unified/day5b.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump({"rows": dict(sorted(stats.items())), "total": len(out), "checks": checks},
          open(ROOT / "results/day5b_build.json", "w"), indent=1)
print(json.dumps({"total": len(out), "checks": checks, "rows": dict(sorted(stats.items()))}, indent=1))
