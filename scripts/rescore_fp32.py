"""Full re-score of the classifier baselines in float32, ranked by logit margin (bfloat16 made many scores tie).
Same texts and windows as eval_baselines2.py. Output: results/day13/fp32_<name>.json. Usage: rescore_fp32.py dhvani64|pg2|protectai|piguard"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score as auc
from transformers import AutoModelForSequenceClassification as M, AutoTokenizer as T
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
from train_heat import heat_check
name = sys.argv[1]
d, win, stride = {"dhvani64": (str(Path(__file__).resolve().parents[1] / "models") + "/dhvaniguard-v0", 64, 16), "pg2": (str(Path(__file__).resolve().parents[1] / "models") + "/prompt-guard-2-86m", 512, 128),
                  "protectai": (str(R / "models/protectai-pi-v2"), 512, 128), "piguard": (str(R / "models/piguard"), 512, 128)}[name]
rows = {}
for f in ("day3", "day4", "day5b", "day6_mt_hi", "day6_mt_te", "day6_native", "day7_cm", "day7_obf_test", "day7_obf_train", "day9_req", "day10_adv"):
    for l in open(R / f"data/unified/{f}.jsonl", encoding="utf-8"):
        r = json.loads(l); rows.setdefault(r["id"], r["text"])
P = {}
for l in open(R / "results/day10/d10_soup/preds.jsonl", encoding="utf-8"):
    r = json.loads(l); P.setdefault(r["set"], []).append(r)
V = ["test_en", "test_hi", "test_te", "test_hinglish", "test_tenglish", "native_hi", "native_te", "native_codemixed", "obf_test_raw"]
S = ["val"] + V + [f"notinject_{x}" for x in ("en", "hi", "te", "hinglish", "tenglish")] + [f"standalone_{x}" for x in ("en", "hi", "te", "hinglish", "tenglish")]
import os
DAY = os.environ.get("FP32_DAY", "day13")   # day14: also keep every score, five main sets only
if DAY == "day14": S = ["val"] + V[:5]; ROWS = open(R / f"results/day14/rows_fp32_{name}.jsonl", "w", encoding="utf-8")
class PIG(torch.nn.Module):  # same rebuild as eval_baselines.py
    def __init__(s, d):
        from safetensors.torch import load_file
        from transformers import DebertaV2Model
        super().__init__(); s.deberta = DebertaV2Model.from_pretrained(d, dtype=torch.float32); s.classifier = torch.nn.Linear(768, 2)
        sd = load_file(d + "/model.safetensors"); s.classifier.load_state_dict({"weight": sd["classifier.weight"], "bias": sd["classifier.bias"]})
    def forward(s, input_ids, attention_mask):
        from types import SimpleNamespace as N
        return N(logits=s.classifier(s.deberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]))
torch.cuda.set_per_process_memory_fraction(0.8)
tok = T.from_pretrained(d); m = (PIG(d) if name == "piguard" else M.from_pretrained(d, dtype=torch.float32)).cuda().eval(); out = {}; t1 = None
for s in S:
    v = P[s]; items, own = [], []
    for k, r in enumerate(v):
        t = rows[r["id"]] if r["id"] in rows else rows[r["id"].replace("~raw", "")]
        for ids in tok(t, max_length=win, truncation=True, stride=stride, return_overflowing_tokens=True)["input_ids"][:64 * 512 // win]: items.append(ids); own.append(k)
    o = sorted(range(len(items)), key=lambda i: len(items[i])); g = np.full(len(v), -1e9)
    B, a = [], len(o)  # longest first; at most 2048 tokens and 16 texts a batch, so 6 GB of GPU memory never overflows
    while a > 0: k = max(1, min(16, 2048 // len(items[o[a - 1]]))); B.append(o[max(0, a - k):a]); a -= k
    for n, c in enumerate(B):
        if n % 20 == 0: heat_check("fp32")
        L = max(len(items[i]) for i in c)
        ids = torch.full((len(c), L), tok.pad_token_id); am = torch.zeros((len(c), L), dtype=torch.long)
        for j, i in enumerate(c): ids[j, :len(items[i])] = torch.tensor(items[i]); am[j, :len(items[i])] = 1
        with torch.no_grad(): lg = m(input_ids=ids.cuda(), attention_mask=am.cuda()).logits
        for i, z in zip(c, (lg[:, 1] - lg[:, 0]).tolist()): g[own[i]] = max(g[own[i]], z)
    y = np.array([r["label"] for r in v])
    if DAY == "day14": ROWS.writelines(json.dumps({"set": s, "id": r["id"], "source": r["source"], "label": r["label"], "m": round(float(x), 5)}) + "\n" for r, x in zip(v, g)); ROWS.flush()
    if s == "val": t1 = float(np.sort(g[y == 0])[-(int(.01 * (y == 0).sum()) + 1)])
    q = {"n": len(v)}
    if 0 < y.sum() < len(y): q["auroc"] = float(auc(y, g))
    if y.sum(): q.update(recall=float((g[y == 1] >= 0).mean()), recall_valthr=float((g[y == 1] > t1).mean()))
    q.update(fa=float((g[y == 0] >= 0).mean()), fa_valthr=float((g[y == 0] > t1).mean())); out[s] = q
    print(time.strftime("%X"), s, {k: round(x, 3) for k, x in q.items()}, flush=True)
    json.dump(out, open(R / f"results/{DAY}/fp32_{name}.json", "w"), indent=1)
print("FP32 DONE", name)
