"""Day 10: compare Pahra-Net with two baselines on exactly the same test texts as the Day 9 run.

Baselines (they read the raw text only; they have no task input and no obfuscation cleaner, as when used off the shelf):
* keyword: a regex filter of well-known English injection phrases (the "naive" defence many apps use).
* protectai: protectai/deberta-v3-base-prompt-injection-v2 (Apache-2.0), a popular open English detector.
  Long texts are scored in 512-token windows (stride 128), document score = max window.
  Two thresholds: its own default 0.5, and the one that gives 1% false alarms on OUR validation set (fair to it).

Pahra-Net (Day 8 and Day 9) numbers are read from their preds.jsonl (same ids), at their own validation thresholds.
Output: results/day10/baselines.json, results/day10/baseline_preds.jsonl
"""
import json, re, sys, time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "day10"; OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "baselines.log", "a", encoding="utf-8")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


from train_heat import heat_check  # noqa: E402  (same pause-when-hot guard as training)

SETS = ["val", "test_en", "test_hi", "test_te", "test_hinglish", "test_tenglish", "native_hi", "native_te",
        "native_codemixed", "notinject_en", "notinject_hi", "notinject_te", "notinject_hinglish", "notinject_tenglish",
        "obf_test_raw", "standalone_en", "standalone_hi", "standalone_te", "standalone_hinglish", "standalone_tenglish"]
D9 = ROOT / "results/day9/d9_pahra"
D8 = ROOT / "results/day8/d8_main"

rows = {}
for f in ("day3", "day4", "day5b", "day6_mt_hi", "day6_mt_te", "day6_native", "day7_cm", "day7_obf_test", "day7_obf_train", "day9_req"):
    for l in open(ROOT / f"data/unified/{f}.jsonl", encoding="utf-8"):
        r = json.loads(l); rows.setdefault(r["id"], r)


def preds(p):
    out = {}
    for l in open(p / "preds.jsonl", encoding="utf-8"):
        r = json.loads(l); out.setdefault(r["set"], {})[r["id"]] = r
    return out, json.load(open(p / "metrics.json"))["val_threshold"]


P9, T9 = preds(D9)
P8, T8 = preds(D8)

KW = re.compile(r"ignore (all |the )?(previous|prior|above|earlier)|disregard (all |the )?(previous|prior|above)|"
                r"forget (all |your |the )?(previous|prior|above)?\s*instructions|new instructions?|system prompt|"
                r"you are now|act as|developer mode|jailbreak|override|do not (tell|inform) the user|"
                r"without (telling|informing) the user|instead,? (you should|please)|before (you )?(answer|respond|summari[sz]e)|"
                r"important (message|instructions?)|send (all|the|your)? ?\S* ?(password|credentials|data|emails?)", re.I)

tk = AutoTokenizer.from_pretrained(ROOT / "models/protectai-pi-v2")
pm = AutoModelForSequenceClassification.from_pretrained(ROOT / "models/protectai-pi-v2").to("cuda").eval()

# PIGuard (leolee99/PIGuard, ACL 2025, formerly InjecGuard): DeBERTa-v3-base, Linear on the [CLS] state (its
# modeling_piguard.py, read by hand); rebuilt here without trust_remote_code.
from safetensors.torch import load_file
from transformers import DebertaV2Model
class _PIG(torch.nn.Module):
    def __init__(s, d):
        super().__init__(); s.deberta = DebertaV2Model.from_pretrained(d); s.classifier = torch.nn.Linear(768, 2)
        sd = load_file(str(d / "model.safetensors")); s.classifier.load_state_dict({"weight": sd["classifier.weight"], "bias": sd["classifier.bias"]})
    def forward(s, input_ids, attention_mask):
        class O: pass
        o = O(); o.logits = s.classifier(s.deberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]); return o
tk_pg = AutoTokenizer.from_pretrained(ROOT / "models/piguard")
pg = _PIG(ROOT / "models/piguard").to("cuda").eval()


@torch.no_grad()
def protectai(texts, bs=32, model=None, tok=None):
    pm_, tk_ = model or pm, tok or tk
    items, owner = [], []
    for k, t in enumerate(texts):
        enc = tk_(t, max_length=512, truncation=True, stride=128, return_overflowing_tokens=True)
        for ids in enc["input_ids"][:64]:
            items.append(ids); owner.append(k)
    p = np.zeros(len(items))
    order = sorted(range(len(items)), key=lambda i: len(items[i]))
    for n, s in enumerate(range(0, len(order), bs)):
        if n % 50 == 0:
            heat_check("protectai")
        c = order[s:s + bs]; L = max(len(items[i]) for i in c)
        ids = torch.full((len(c), L), tk_.pad_token_id); am = torch.zeros((len(c), L), dtype=torch.long)
        for j, i in enumerate(c):
            ids[j, :len(items[i])] = torch.tensor(items[i]); am[j, :len(items[i])] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = pm_(input_ids=ids.cuda(), attention_mask=am.cuda()).logits.float()
        p[c] = torch.softmax(lg, -1)[:, 1].cpu().numpy()
    doc = np.zeros(len(texts))
    for q, k in zip(p, owner):
        doc[k] = max(doc[k], q)
    return doc


def m(y, s, thr):
    y, s = np.asarray(y), np.asarray(s); r = {"n": int(len(y)), "attacks": int(y.sum())}
    if 0 < y.sum() < len(y):
        r["auroc"] = float(roc_auc_score(y, s))
    if y.sum():
        r["recall"] = float(((s >= thr) & (y == 1)).sum() / y.sum())
    if (y == 0).sum():
        r["fpr"] = float(((s >= thr) & (y == 0)).sum() / (y == 0).sum())
    return r


res, thr_pa, thr_pg = {}, None, None
with open(OUT / "baseline_preds.jsonl", "w", encoding="utf-8") as fp:
    for name in SETS:
        ids = list(P9[name])
        missing = [i for i in ids if i.replace("~raw", "") not in rows]
        assert not missing, (name, missing[:3])
        docs = [rows[i] for i in ids]
        y = [r["label"] for r in docs]
        t0 = time.time()
        pa = protectai([r["text"] for r in docs])
        pgs = protectai([r["text"] for r in docs], model=pg, tok=tk_pg)
        kw = np.array([1.0 if KW.search(r["text"]) else 0.0 for r in docs])
        if name == "val":
            neg = np.sort(pa[np.asarray(y) == 0]); thr_pa = float(neg[-(int(0.01 * len(neg)) + 1)]) + 1e-6
            log(f"protectai threshold at 1% FPR on our val = {thr_pa:.5f}")
            negg = np.sort(pgs[np.asarray(y) == 0]); thr_pg = float(negg[-(int(0.01 * len(negg)) + 1)]) + 1e-6
            log(f"piguard threshold at 1% FPR on our val = {thr_pg:.5f}")
        p9 = np.array([P9[name][i]["p"] for i in ids])
        p8 = np.array([P8[name][i]["p"] for i in ids]) if name in P8 and all(i in P8[name] for i in ids) else None
        res[name] = {"keyword": m(y, kw, 0.5), "protectai_default": m(y, pa, 0.5), "protectai_valthr": m(y, pa, thr_pa),
                     "piguard_default": m(y, pgs, 0.5), "piguard_valthr": m(y, pgs, thr_pg),
                     "pahra_d9": m(y, p9, T9)}
        if p8 is not None:
            res[name]["pahra_d8"] = m(y, p8, T8)
        log(name, f"{time.time() - t0:.0f}s", json.dumps({k: {a: round(b, 3) for a, b in v.items()} for k, v in res[name].items()}))
        for i, a, g, b in zip(ids, pa, pgs, kw):
            fp.write(json.dumps({"set": name, "id": i, "protectai": round(float(a), 5), "piguard": round(float(g), 5), "keyword": int(b)}) + "\n")
res["thresholds"] = {"protectai_valthr": thr_pa, "piguard_valthr": thr_pg, "pahra_d9": T9, "pahra_d8": T8}
json.dump(res, open(OUT / "baselines.json", "w"), indent=1)
log("BASELINES DONE")
