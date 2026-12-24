"""Leave-one-source-out table. For each hidden benchmark H: test rows whose own source is H (attacks and safe texts),
scored by (a) Pahra-Lite trained without H, (b) the normal Pahra-Lite, (c) public detectors. Threshold 0.5; AUROC is threshold-free.
Usage: lodo_table.py [day14] -> results/day14/lodo_table.json"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
R = Path(__file__).resolve().parents[1] / "results"; DAY = sys.argv[1] if len(sys.argv) > 1 else "day14"; PRE = "lodo_smoke_" if "smoke" in DAY else "lodo_"
SETS = ["test_en", "test_hi", "test_te", "test_hinglish", "test_tenglish"]
def load(f, k="p"):
    D = defaultdict(dict)
    if Path(f).exists():
        for l in open(f, encoding="utf-8"):
            r = json.loads(l); D[r["set"]][r["id"]] = (r["source"], r["label"], r[k])
    return D
lite = load(R / "day11/d11_lite/preds.jsonl"); net = load(R / "day10/d10_soup/preds.jsonl")
pub = {n: load(R / f"day14/rows_fp32_{n}.jsonl", "m") for n in ("pg2", "protectai", "piguard", "dhvani64")}
rng = np.random.default_rng(0)
def score(D, s, H, thr):
    v = [(y, p) for src, y, p in D.get(s, {}).values() if src == H]
    if not v: return None
    y, p = map(np.array, zip(*v)); o = {"attacks": int(y.sum()), "safe": int((1 - y).sum())}
    if 0 < y.sum() < len(y):
        o["auroc"] = float(roc_auc_score(y, p)); b = []
        for _ in range(300):
            i = rng.integers(0, len(y), len(y))
            if 0 < y[i].sum() < len(y): b.append(roc_auc_score(y[i], p[i]))
        o["ci"] = [float(x) for x in np.percentile(b, [2.5, 97.5])]
    if y.sum(): o["recall"] = float((p[y == 1] >= thr).mean())
    if (1 - y).sum(): o["fa"] = float((p[y == 0] >= thr).mean())
    return o
out = {}
for H in ("bipia", "agentdojo", "injecagent"):
    lo = load(R / DAY / f"{PRE}{H}/preds.jsonl")
    if not lo: continue
    others = [(y, p) for s in SETS for src, y, p in lo[s].values() if src != H]
    out[H] = {"seen_sources_recall": float(np.mean([p >= .5 for y, p in others if y])), "seen_sources_fa": float(np.mean([p >= .5 for y, p in others if not y]))}
    print("\n##", H, {k: round(v, 3) for k, v in out[H].items()})
    for s in SETS + ["pooled"]:
        row = {}
        for n, D, t in [("hidden", lo, .5), ("lite", lite, .5), ("net", net, .5)] + [(n, d, 0) for n, d in pub.items()]:
            if s == "pooled": D = {"pooled": {(a, i): v for a in SETS for i, v in D.get(a, {}).items()}}
            row[n] = score(D, s, H, t)
        out[H][s] = row
        print(f"{s:14}", " | ".join(f"{n}: " + (f"{v.get('auroc', float('nan')):.3f} r{100*v.get('recall', 0):.0f} fa{100*v.get('fa', 0):.1f} ({v['attacks']}+{v['safe']})" if v else "-") for n, v in row.items()))
json.dump(out, open(R / DAY / "lodo_table.json", "w"), indent=1)
