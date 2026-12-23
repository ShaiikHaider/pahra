"""Are baseline AUROCs hurt by bfloat16 rounding / saturated softmax? Re-score a fixed 500-doc sample in float32,
ranking by the logit margin (no ceiling). Output: results/day13/precision_check.json"""
import json, random, sys, time
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score as auc
from transformers import AutoModelForSequenceClassification as M, AutoTokenizer as T
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
from train_heat import heat_check
rows = {}
for f in ("day3", "day4", "day5b", "day6_mt_hi", "day6_mt_te", "day6_native", "day7_cm", "day9_req"):
    for l in open(R / f"data/unified/{f}.jsonl", encoding="utf-8"):
        r = json.loads(l); rows.setdefault(r["id"], r["text"])
out = {}
for name, d, tag, win, stride in (("dhvani512", str(Path(__file__).resolve().parents[1] / "models") + "/dhvaniguard-v0", "_dhvani512", 512, 128), ("dhvani64", str(Path(__file__).resolve().parents[1] / "models") + "/dhvaniguard-v0", "_dhvani64", 64, 16), ("pg2", str(R / "models/prompt-guard-2-86m"), "", 512, 128)):
    p = R / f"results/day12/baselines2_preds{tag}.jsonl"
    if not Path(d).exists() or not p.exists(): print("skip", name, p.exists(), Path(d).exists()); continue
    by = {}
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if "promptguard2" in r: by.setdefault(r["set"], []).append(r)
    tok = T.from_pretrained(d); m = M.from_pretrained(d, dtype=torch.float32).cuda().eval()
    for s in ("val", "test_en", "test_hi", "test_te", "native_hi"):
        v = [r for r in by.get(s, []) if r["id"] in rows]; random.Random(0).shuffle(v); v = v[:500]
        if not v: continue
        items, own = [], []
        for k, r in enumerate(v):
            for ids in tok(rows[r["id"]], max_length=win, truncation=True, stride=stride, return_overflowing_tokens=True)["input_ids"][:64 * 512 // win]: items.append(ids); own.append(k)
        o = sorted(range(len(items)), key=lambda i: len(items[i])); g = np.full(len(v), -1e9)
        for n, a in enumerate(range(0, len(o), 32)):
            if n % 50 == 0: heat_check("precision")
            c = o[a:a + 32]; L = max(len(items[i]) for i in c)
            ids = torch.full((len(c), L), tok.pad_token_id); am = torch.zeros((len(c), L), dtype=torch.long)
            for j, i in enumerate(c): ids[j, :len(items[i])] = torch.tensor(items[i]); am[j, :len(items[i])] = 1
            with torch.no_grad(): lg = m(input_ids=ids.cuda(), attention_mask=am.cuda()).logits
            for i, z in zip(c, (lg[:, 1] - lg[:, 0]).tolist()): g[own[i]] = max(g[own[i]], z)
        y = np.array([r["label"] for r in v]); old = np.array([r["promptguard2"] for r in v])
        t = np.sort(g[y == 0])[-(int(.01 * (y == 0).sum()) + 1)]
        out[f"{name}/{s}"] = q = {"n": len(v), "auroc_saved": auc(y, old), "auroc_fp32": auc(y, g), "recall": float((g[y == 1] >= 0).mean()), "fa": float((g[y == 0] >= 0).mean()), "recall_at_1fa": float((g[y == 1] > t).mean()), "distinct_saved": len(set(old)), "distinct_fp32": len(set(g))}
        print(time.strftime("%X"), name, s, {k: round(x, 3) for k, x in q.items()}, flush=True)
    del m; torch.cuda.empty_cache()
json.dump(out, open(R / "results/day13/precision_check.json", "w"), indent=1)
