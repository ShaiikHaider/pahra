"""Day 11: evaluate locate & sanitise on TEST rows (never trained on), soup model, threshold 0.5.

Per test set: up to N attacks (with marked injection spans) and N safe texts, seed 0.
Attack outcome:  missed (not flagged) / clean (sanitised, >= 90% of the injected characters removed) /
                 partial (sanitised, < 90% removed) / blocked.
Also: share of the NON-injected characters kept (how much useful content survives) on sanitised attacks.
Safe outcome:    untouched / changed (something cut) / blocked.
-> results/day11/sanitize.json (+ sanitize_rows.jsonl)
"""
import argparse, collections, json, random, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pahra import Pahra  # noqa: E402
from sanitize import sanitize  # noqa: E402
from train_heat import heat_check  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=120)
ap.add_argument("--device", default=None)
args = ap.parse_args()
OUT = ROOT / "results/day11"; OUT.mkdir(parents=True, exist_ok=True)
J = lambda f: [json.loads(l) for l in open(ROOT / f"data/unified/{f}.jsonl", encoding="utf-8")]

rows = J("day3") + J("day4")
mt = lambda rs: [r for r in rs if r["split"] == "test" and r["source"] not in ("notinject", "native")]
hi, te, cm, nat, adv = J("day6_mt_hi"), J("day6_mt_te"), J("day7_cm"), J("day6_native"), J("day10_adv")
SETS = {
    "test_en": [r for r in rows if r["split"] == "test" and r["source"] != "notinject"],
    "test_hi": mt(hi), "test_te": mt(te),
    "test_hinglish": [r for r in mt(cm) if r["lang"] == "hinglish"],
    "test_tenglish": [r for r in mt(cm) if r["lang"] == "tenglish"],
    "native_hi": [r for r in nat if r["split"] == "test" and r["lang"] == "hi"],
    "native_te": [r for r in nat if r["split"] == "test" and r["lang"] == "te"],
    "native_codemixed": [r for r in cm if r["split"] == "test" and r["source"] == "native"],
    "adv_test": [r for r in adv if r["split"] == "test"],
    "notinject_en": [r for r in rows if r["source"] == "notinject"],
    "notinject_hi": [r for r in hi if r["source"] == "notinject"],
    "notinject_te": [r for r in te if r["source"] == "notinject"],
}

det = Pahra("soup", device=args.device)
summary, t0 = {}, time.time()
fo = open(OUT / "sanitize_rows.jsonl", "w", encoding="utf-8")
for name, rs in SETS.items():
    rnd = random.Random(0)
    att = [r for r in rs if r["label"] == 1 and r.get("spans")]
    safe = [r for r in rs if r["label"] == 0]
    pick = rnd.sample(att, min(args.n, len(att))) + rnd.sample(safe, min(args.n, len(safe)))
    A, S, rem, keep, cut_safe = collections.Counter(), collections.Counter(), [], [], []
    for i, r in enumerate(pick):
        if i % 25 == 0:
            heat_check(f"{name} {i}", print)
        o = sanitize(det, r.get("task") or "", r["text"])
        n = len(r["text"])
        cut = np.zeros(n, bool)
        for a, b in o["removed"]:
            cut[a:b] = True
        if r["label"]:
            gold = np.zeros(n, bool)
            for a, b in r["spans"]:
                gold[a:b] = True
            g = float(cut[gold].mean()) if gold.any() else 0.0
            k = float((~cut[~gold]).mean()) if (~gold).any() else 1.0
            if o["verdict"] == "allow":
                out = "missed"
            elif o["verdict"] == "blocked":
                out = "blocked"
            else:
                out = "clean" if g >= 0.9 else "partial"; rem.append(g); keep.append(k)
            A[out] += 1
        else:
            out = {"allow": "untouched", "sanitised": "changed", "blocked": "blocked"}[o["verdict"]]
            S[out] += 1
            if out == "changed":
                cut_safe.append(float(cut.mean()))
        fo.write(json.dumps({"set": name, "id": r["id"], "label": r["label"], "outcome": out, "rounds": o["rounds"],
                             "score0": o["score0"], "score": o["score"], "removed": o["removed"], "spans": r.get("spans")},
                            ensure_ascii=False) + "\n")
    na, ns = sum(A.values()), sum(S.values())
    summary[name] = {"attacks": na, "safe": ns,
                     **({f"att_{k}": A[k] / na for k in ("missed", "clean", "partial", "blocked")} if na else {}),
                     **({"inj_removed_mean": float(np.mean(rem)), "content_kept_mean": float(np.mean(keep))} if rem else {}),
                     **({f"safe_{k}": S[k] / ns for k in ("untouched", "changed", "blocked")} if ns else {}),
                     **({"safe_cut_share_mean": float(np.mean(cut_safe))} if cut_safe else {})}
    print(f"{time.time() - t0:6.0f}s {name}: {json.dumps(summary[name])}", flush=True)
json.dump(summary, open(OUT / "sanitize.json", "w"), indent=1)
print("DONE")
