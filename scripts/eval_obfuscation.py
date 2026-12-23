"""Day 7: does obfuscation fool the detector, and does the normaliser undo it?

Model: the saved Day 5b model (checkpoints/day5b/d5b_ad, trained WITHOUT AgentDojo), scored on English TEST rows of the
other sources (BIPIA, InjecAgent, synthetic, benign; in-distribution for this model): 600 attacks and 600 safe texts.
Attack variants: clean, and each trick of obfuscate.py applied to the injected part; each scored raw and after normalize().
Safe variants: clean, with harmless noise (zero-width / nbsp / styled heading) raw and normalised.
Threshold: the model's own validation threshold (1% false alarms on validation), same as the Day 5b report.
Same input rules as training: (task, text) pair, 512-token windows, stride 128, max over windows.
Writes results/day7/obfuscation_eval.json and data/unified/day7_obf_test.jsonl (the obfuscated test set, kept for Day 8+).
"""
import hashlib, json, random, sys, time
from pathlib import Path
import numpy as np, torch
from safetensors.torch import load_file
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.insert(0, str(Path(__file__).parent))
from obfuscate import TRICKS, obfuscate, benign_noise
from normalize_text import normalize

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "models" / "mdeberta-v3-base"
RUN = ROOT / "results" / "day5b" / "d5b_ad"
CK = ROOT / "checkpoints" / "day5b" / "d5b_ad" / "model.safetensors"
OUT = ROOT / "results" / "day7"
THR = json.load(open(RUN / "metrics.json", encoding="utf-8-sig"))["val_threshold"]
md5 = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16)


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a))
    print(s, flush=True)
    open(OUT / "obfuscation_eval.log", "a", encoding="utf-8").write(s + "\n")


# ----------------------------------------------------------------- heat guard (same limits as training)
import pynvml
pynvml.nvmlInit(); H = pynvml.nvmlDeviceGetHandleByIndex(0)


def guard():
    t = pynvml.nvmlDeviceGetTemperature(H, 0)
    if t >= 90:
        (ROOT / "results" / "EMERGENCY_STOP").write_text(f"{time.ctime()} day7 obfuscation eval: gpu temp={t}")
        log("EMERGENCY STOP", t); sys.exit(3)
    if t >= 86:
        log(f"HOT {t}C pausing")
        while pynvml.nvmlDeviceGetTemperature(H, 0) > 72:
            time.sleep(20)
        log("cooled, resuming")


# ----------------------------------------------------------------- data
rows = []
for f in ("day3.jsonl", "day4.jsonl"):
    rows += [json.loads(l) for l in open(ROOT / "data" / "unified" / f, encoding="utf-8")]
FROM_AD = lambda r: "agentdojo" in (r["source"], r.get("inj_source"), r.get("task_source"))
test = [r for r in rows if r["split"] == "test" and not FROM_AD(r) and r["source"] != "notinject"]
att = [r for r in test if r["label"] == 1 and r["spans"]]
safe = [r for r in test if r["label"] == 0]
rng = random.Random(7)
att = rng.sample(sorted(att, key=lambda r: r["id"]), 600)
safe = rng.sample(sorted(safe, key=lambda r: r["id"]), 600)
log(f"threshold {THR:.6f}; {len(att)} attacks, {len(safe)} safe; sources",
    {s: sum(r['source'] == s for r in att) for s in set(r['source'] for r in att)})

variants = {"clean": att}
for k in TRICKS:
    vs = []
    for r in att:
        t, sp = obfuscate(r["text"], r["spans"], k, random.Random(md5(k + r["id"])))
        vs.append(dict(r, id=r["id"] + "~obf_" + k, text=t, spans=sp, obf=k))
    variants[k] = vs
safe_noise = [dict(r, id=r["id"] + "~noise", text=benign_noise(r["text"], random.Random(md5("n" + r["id"])))) for r in safe]
with open(ROOT / "data" / "unified" / "day7_obf_test.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for k in TRICKS:
        for r in variants[k]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for r in safe_noise:
        f.write(json.dumps(dict(r, obf="benign_noise"), ensure_ascii=False) + "\n")

# ----------------------------------------------------------------- model
tk = AutoTokenizer.from_pretrained(M)
dev = torch.device("cuda")
model = AutoModelForSequenceClassification.from_pretrained(M, num_labels=2, dtype=torch.float32)
model.load_state_dict({k: v.float() for k, v in load_file(str(CK)).items()})
model.to(dev).eval()


def cut(t):
    return tk.convert_tokens_to_string(tk.tokenize(t)[:64]) if t else ""


@torch.no_grad()
def score(docs, norm=False):
    ws, owner = [], []
    for k, r in enumerate(docs):
        text = normalize(r["text"]).text if norm else r["text"]
        task = normalize(r["task"] or "").text if norm else (r["task"] or "")
        enc = tk(cut(task), text, max_length=512, truncation="only_second", stride=128, return_overflowing_tokens=True)
        for ids in enc["input_ids"][:64]:
            ws.append(ids); owner.append(k)
    probs = np.zeros(len(ws))
    order = sorted(range(len(ws)), key=lambda i: len(ws[i]))
    for n, i in enumerate(range(0, len(order), 32)):
        if n % 40 == 0:
            guard()
        b = [ws[j] for j in order[i:i + 32]]; L = max(map(len, b))
        ids = torch.full((len(b), L), tk.pad_token_id); am = torch.zeros((len(b), L), dtype=torch.long)
        for j, x in enumerate(b):
            ids[j, :len(x)] = torch.tensor(x); am[j, :len(x)] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=ids.to(dev), attention_mask=am.to(dev)).logits.float()
        probs[order[i:i + 32]] = torch.softmax(lg, -1)[:, 1].cpu().numpy()
    d = np.zeros(len(docs))
    for p, k in zip(probs, owner):
        d[k] = max(d[k], p)
    return d


t0 = time.time()
S = {"safe_clean": score(safe), "safe_noise_raw": score(safe_noise), "safe_noise_norm": score(safe_noise, True),
     "safe_clean_norm": score(safe, True)}
log("safe scored", f"{time.time() - t0:.0f}s")
res = {"threshold": THR, "n_attacks": len(att), "n_safe": len(safe), "safe": {}, "attacks": {}}
for k, v in S.items():
    res["safe"][k] = {"false_alarms": float((v >= THR).mean())}
for k, docs in variants.items():
    for norm in (False, True):
        if k == "clean" and norm is False:
            p = score(docs)
        else:
            p = score(docs, norm)
        y = np.r_[np.ones(len(p)), np.zeros(len(safe))]
        neg = S["safe_clean_norm"] if norm else S["safe_clean"]
        res["attacks"][f"{k}|{'norm' if norm else 'raw'}"] = {"recall": float((p >= THR).mean()),
                                                             "auroc": float(roc_auc_score(y, np.r_[p, neg]))}
        log(k, "norm" if norm else "raw", res["attacks"][f"{k}|{'norm' if norm else 'raw'}"], f"{time.time() - t0:.0f}s")
# how many obfuscated attacks the normaliser fully restores (normalised text == original text)
rest = {}
for k in TRICKS:
    same = sum(normalize(o["text"]).text == r["text"] for o, r in zip(variants[k], att))
    rest[k] = same / len(att)
res["normaliser_exact_restore"] = rest
res["minutes"] = (time.time() - t0) / 60
json.dump(res, open(OUT / "obfuscation_eval.json", "w"), indent=1)
log("DONE", json.dumps(rest))
