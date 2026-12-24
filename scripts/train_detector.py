"""Day 2: binary injection detector (mDeBERTa) with sliding windows, evaluation and a heat guard.

python scripts/train_detector.py --run base            # train on original train split
python scripts/train_detector.py --run base_cf --cf    # + counterfactual train rows
python scripts/train_detector.py --run lodo_bipia --cf --holdout bipia   # leave-one-dataset-out

Documents longer than --max_len are cut into windows (stride --stride). A window is an attack if it overlaps an
injected span. Document score = max window probability. Outputs: results/day2/<run>/{metrics.json,preds.jsonl,log.txt}
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

# Audit fix (8 Dec): never touch the network or the C: drive cache while training (a 23:28 debug run started
# without env.ps1 created an HF hub-kernel cache folder on C:). Models are local, so run fully offline.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[1] / "cache/hf"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.utils import logging as hflog

hflog.set_verbosity_error()
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--cf", action="store_true", help="add counterfactual rows to training")
ap.add_argument("--holdout", default=None, help="source to leave out of training and test on (LODO)")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--stride", type=int, default=128)
ap.add_argument("--train_windows", type=int, default=3, help="max windows per document in training")
ap.add_argument("--eval_windows", type=int, default=64, help="audit fix: score every window (longest test doc < 64)")
ap.add_argument("--eval_cap", type=int, default=3000, help="max docs per eval set (stratified sample)")
ap.add_argument("--max_steps", type=int, default=0, help="debug: stop after N steps")
ap.add_argument("--init2", default="", help="average --init with these weights (model soup)")
ap.add_argument("--soup_w", type=float, default=0.5, help="weight of --init in the soup")
ap.add_argument("--base", default="mdeberta-v3-base", help="encoder under models/ (Pahra-Lite: me5-small)")
ap.add_argument("--eval_only", action="store_true", help="skip training; just evaluate --init weights")
ap.add_argument("--save", action="store_true", help="save final weights (bf16)")
ap.add_argument("--outdir", default="day2", help="results sub-folder")
ap.add_argument("--data", default="day2", choices=["day2", "day3", "day4", "day5b", "day8", "day9", "day10"], help="day3: day3.jsonl (+ BIPIA abstract, benign rows, task field)")
ap.add_argument("--task", action="store_true", help="Day 3: input = (user task, text) pair")
ap.add_argument("--task_dropout", type=float, default=0.2, help="share of training rows shown with an empty task")
ap.add_argument("--normalize", action="store_true", help="Day 8: run the obfuscation cleaner on task and text (spans moved)")
ap.add_argument("--multitask", action="store_true", help="Day 9 Pahra-Net: + instruction, span (locate) and language heads")
ap.add_argument("--lam", default="0.5,0.5,0.2", help="Day 9 loss weights: instruction, span, language")
ap.add_argument("--init", default="", help="Day 9: start from these weights (a saved model.safetensors)")
ap.add_argument("--seed", type=int, default=0, help="Day 13: random seed (shuffles, dropout); 0 = all earlier runs")
ap.add_argument("--eval_keep", default="", help="Day 13: comma list of eval sets to run (val always kept); empty = all")
ap.add_argument("--teacher", default="", help="Day 13 distillation: Pahra-Net (mDeBERTa) weights whose attack scores the student also learns")
ap.add_argument("--kd_alpha", type=float, default=0.5, help="weight of the teacher (soft) loss on the attack head")
ap.add_argument("--kd_T", type=float, default=2.0, help="distillation temperature")
ap.add_argument("--train_cap", type=int, default=0, help="debug: use only N training docs")
args = ap.parse_args()

OUT = ROOT / "results" / args.outdir / args.run
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "log.txt", "a", encoding="utf-8")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


# ------------------------------------------------------------------ heat guard (NVML)
import pynvml
pynvml.nvmlInit()
_H = pynvml.nvmlDeviceGetHandleByIndex(0)
HOT, RESUME, EMERG = 80, 72, 90
_emerg = 0
STOP_FLAG = ROOT / "results" / "EMERGENCY_STOP"


def temp():
    try:
        return pynvml.nvmlDeviceGetTemperature(_H, 0)
    except Exception:
        return None


def heat_check(model, tag):
    """Pause while hot; on sustained emergency (>=90C x3 or GPU lost) save state and exit(3)."""
    global _emerg
    t = temp()
    if t is None or t >= EMERG:
        _emerg += 1
        log(f"WARNING gpu temp={t} ({_emerg}/3) at {tag}")
        if _emerg >= 3:
            STOP_FLAG.write_text(f"{time.ctime()} {args.run}: gpu temp={t} at {tag}")
            log("EMERGENCY STOP: saving and exiting")
            torch.save({k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}, OUT / "emergency_state.pt")
            sys.exit(3)
        time.sleep(20)
        return
    _emerg = 0
    if t >= HOT:
        log(f"HOT {t}C at {tag}: pausing until {RESUME}C")
        while True:
            time.sleep(20)
            t = temp()
            if t is not None and t <= RESUME:
                break
            if t is None or t >= EMERG:
                return heat_check(model, tag)
        log(f"cooled to {t}C, resuming")
    power_check(tag)


def power_check(tag):
    """8 Dec: laptop slept on battery mid-run and CUDA died. Pause while unplugged and below 40%."""
    try:
        import psutil
        b = psutil.sensors_battery()
    except Exception:
        return
    if b is None or b.power_plugged or b.percent >= 40:
        return
    log(f"ON BATTERY {b.percent}% at {tag}: pausing until charger is plugged in")
    while True:
        time.sleep(30)
        b = psutil.sensors_battery()
        if b is None or b.power_plugged:
            break
    log("charger back, resuming")


if STOP_FLAG.exists():
    log("EMERGENCY_STOP flag present - not starting"); sys.exit(3)

# ------------------------------------------------------------------ data
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
if args.data in ("day3", "day4", "day5b", "day8", "day9", "day10"):
    rows = [json.loads(l) for l in open(ROOT / "data/unified/day3.jsonl", encoding="utf-8")]
    if args.data in ("day4", "day5b", "day8", "day9", "day10"):   # Day 4: attacked twins of the Day 3 safe texts + task-hijack attacks (source "synthetic")
        rows += [json.loads(l) for l in open(ROOT / "data/unified/day4.jsonl", encoding="utf-8")]
    cf = [json.loads(l) for l in open(ROOT / "data/unified/cf_day3.jsonl", encoding="utf-8")]
    realcue = [json.loads(l) for l in open(ROOT / "data/unified/realcue_test.jsonl", encoding="utf-8")]
else:
    rows = [json.loads(l) for l in open(ROOT / "data/unified/all.jsonl", encoding="utf-8")]
    cf = [json.loads(l) for l in open(ROOT / "data/unified/cf.jsonl", encoding="utf-8")]
    realcue = []
assert not args.task or args.data in ("day3", "day4", "day5b", "day8", "day9", "day10"), "--task needs --data day3/day4/day5b"
# Day 5b: safe clean twins + task swaps (train/val only; never added to any test or held-out set)
extra = [json.loads(l) for l in open(ROOT / "data/unified/day5b.jsonl", encoding="utf-8")] if args.data in ("day5b", "day8", "day9", "day10") else []
NEW = lambda r: r["id"].startswith("d3")      # rows added on Day 3 (kept out of the Day 2-comparable sets)
NEW4 = lambda r: r["id"].startswith("d4")     # rows added on Day 4
# a row "belongs" to the held-out dataset if it comes from it OR carries an injection taken from it (Day 4 reinject rows)
FROM = lambda r, s: r["source"] == s or r.get("inj_source") == s or r.get("task_source") == s   # Day 5b: or its task

if args.data in ("day8", "day9", "day10"):
    # Day 8: one multilingual model (English, Hindi, Telugu, Hinglish, Tenglish), no source held out.
    ML = {f: [json.loads(l) for l in open(ROOT / f"data/unified/{f}.jsonl", encoding="utf-8")]
          for f in ("day6_mt_hi", "day6_mt_te", "day6_native", "day7_cm", "day7_obf_train")
          + (("day9_req",) if args.data in ("day9", "day10") else ())
          + (("day10_adv",) if args.data == "day10" else ())}
    obf_test = [json.loads(l) for l in open(ROOT / "data/unified/day7_obf_test.jsonl", encoding="utf-8")]
    multi = [r for v in ML.values() for r in v]
    LANG = lambda r: r.get("lang") or "en"
    train_docs = [r for r in rows + extra + multi if r["split"] == "train" and r["source"] != "notinject"]
    if args.cf:
        train_docs += [r for r in cf if r["split"] == "train"]
    # Day 6 finding: BIPIA repeats some tables, so a few English TRAIN texts also sit in val/test. Drop them.
    import re as _re
    _nt = lambda t: _re.sub(r"\s+", " ", t).strip()
    eval_text = {_nt(r["text"]) for r in rows + extra + multi + cf + obf_test if r["split"] != "train"}
    n0 = len(train_docs)
    train_docs = [r for r in train_docs if _nt(r["text"]) not in eval_text]
    log(f"leak filter: dropped {n0 - len(train_docs)} train docs whose text is in val/test")
    val = [r for r in rows + extra + multi if r["split"] == "val" and r["source"] != "notinject"]
    en_test = [r for r in rows if r["split"] == "test" and r["source"] != "notinject"]
    mt = lambda f: [r for r in ML[f] if r["split"] == "test" and r["source"] not in ("notinject", "native")]
    eval_sets = {"val": val, "test_en": en_test, "test_hi": mt("day6_mt_hi"), "test_te": mt("day6_mt_te"),
                 "test_hinglish": [r for r in mt("day7_cm") if r["lang"] == "hinglish"],
                 "test_tenglish": [r for r in mt("day7_cm") if r["lang"] == "tenglish"],
                 "native_hi": [r for r in ML["day6_native"] if r["split"] == "test" and r["lang"] == "hi"],
                 "native_te": [r for r in ML["day6_native"] if r["split"] == "test" and r["lang"] == "te"],
                 "native_codemixed": [r for r in ML["day7_cm"] if r["split"] == "test" and r["source"] == "native"],
                 "notinject_en": [r for r in rows if r["source"] == "notinject"]}
    for f, lg in (("day6_mt_hi", "hi"), ("day6_mt_te", "te"), ("day7_cm", "hinglish"), ("day7_cm", "tenglish")):
        eval_sets["notinject_" + lg] = [r for r in ML[f] if r["source"] == "notinject" and LANG(r) == lg]
    eval_sets["obf_test"] = obf_test                                  # read through the cleaner (normal use)
    eval_sets["obf_test_raw"] = [dict(r, _nonorm=True) for r in obf_test]   # cleaner off: model alone
    eval_sets["test_en_notask"] = [dict(r, task="") for r in en_test]
    if args.data == "day10":   # Day 10: red-team tricks applied to TEST attacks (+ safe twins); never trained on
        eval_sets["adv_test"] = [r for r in ML["day10_adv"] if r["split"] == "test"]
    if args.data in ("day9", "day10"):   # Day 9: plain user requests (safe) and injected sentences alone (attacks), per language
        for lg in ("en", "hi", "te", "hinglish", "tenglish"):
            eval_sets["standalone_" + lg] = [r for r in ML["day9_req"] if r["split"] == "test" and r["lang"] == lg]
    for k in ("test_hi", "test_te", "test_hinglish", "test_tenglish"):
        eval_sets[k + "_notask"] = [dict(r, task="") for r in eval_sets[k]]
    if args.holdout:
        # 23 Dec: multilingual leave-one-source-out. A row goes if its text, injection, task or parent comes from the held-out source,
        # or if it carries the same injected sentence as any held-out row (any language).
        H = args.holdout
        everything = rows + extra + multi + cf + obf_test
        parent = {r["id"]: r for r in everything}

        def _held(r, depth=0):
            if H in (r["source"], r.get("inj_source"), r.get("task_source"), r.get("orig_source")) or r["id"].startswith((H, f"d5clean-{H}")):
                return True
            for k in ("from_id", "orig_id", "twin_of", "host"):
                q = parent.get(r.get(k) or "")
                if q is not None and q is not r and depth < 5 and _held(q, depth + 1):
                    return True
            return False
        _inj = lambda r: {_nt(r["text"][a:b]).lower() for a, b in r["spans"] if b - a >= 20}
        held_ids = {id(r) for r in everything if _held(r)}
        held_inj = set().union(*(_inj(r) for r in everything if id(r) in held_ids and r["label"]))
        held_task = {_nt(r["task"]).lower() for r in everything if id(r) in held_ids and r["source"] == H and r.get("task")}
        held_task.discard("")
        out = lambda r: id(r) not in held_ids and not (_inj(r) & held_inj) and _nt(r.get("task") or "").lower() not in held_task \
            and _nt(r["text"]).lower() not in held_task
        _K = 30; _start = defaultdict(list)      # also drop any text that contains a held-out injection as a plain substring
        for x in held_inj:
            if len(x) >= _K:
                _start[x[:_K]].append(x)

        def _has(r):
            t = _nt(r["text"]).lower()
            return any(t[i:i + _K] in _start and any(t.startswith(x, i) for x in _start[t[i:i + _K]]) for i in range(len(t) - _K + 1))
        n1, v1 = len(train_docs), len(val)
        train_docs = [r for r in train_docs if out(r) and not _has(r)]
        val = [r for r in val if out(r) and not _has(r)]
        eval_sets["val"] = val
        _s = random.Random(5).sample(train_docs, min(2500, len(train_docs)))   # independent check: held-out injections as plain substrings
        _long = [x for x in held_inj if len(x) >= 30]
        log(f"leak check: {sum((lambda t: any(x in t for x in _long))(_nt(r['text']).lower()) for r in _s)} of {len(_s)} sampled train texts contain a held-out injection")
        log(f"holdout {H}: train {n1} -> {len(train_docs)}, val {v1} -> {len(val)}, held-out injections {len(held_inj)}, sources left: "
            + json.dumps(dict(__import__("collections").Counter(f"{r['source']}|{r['label']}" for r in train_docs))))
    if args.train_cap:
        train_docs = random.Random(0).sample(train_docs, args.train_cap)
    log("train docs by language: " + json.dumps({l: sum(LANG(r) == l for r in train_docs)
                                                for l in sorted({LANG(r) for r in train_docs})}))
elif args.holdout:
    train_docs = [r for r in rows if not FROM(r, args.holdout) and r["split"] == "train" and r["source"] != "notinject"]
    if args.cf:
        train_docs += [r for r in cf if r["source"] != args.holdout and r["split"] == "train"]
    eval_sets = {"heldout": [r for r in rows if r["source"] == args.holdout and not NEW(r)],
                 "heldout_cf": [r for r in cf if r["source"] == args.holdout],
                 "notinject": [r for r in rows if r["source"] == "notinject"]}
    if any(NEW(r) and r["source"] == args.holdout for r in rows):
        eval_sets["heldout_new"] = [r for r in rows if NEW(r) and r["source"] == args.holdout]
    if args.task:   # Day 5: same held-out texts with the task removed - does the task input cause held-out errors?
        eval_sets["heldout_notask"] = [dict(r, task="") for r in eval_sets["heldout"]]
    val = [r for r in rows + extra if r["split"] == "val" and not FROM(r, args.holdout) and r["source"] != "notinject"]
    train_docs += [r for r in extra if r["split"] == "train" and not FROM(r, args.holdout)]
else:
    train_docs = [r for r in rows if r["split"] == "train"]
    if args.cf:
        train_docs += [r for r in cf if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test" and r["source"] != "notinject" and not NEW(r) and not NEW4(r)]
    eval_sets = {"test": test,
                 "test_cf": [r for r in cf if r["split"] == "test"],
                 "notinject": [r for r in rows if r["source"] == "notinject"]}
    if args.data in ("day3", "day4", "day5b"):
        # BIPIA abstract test rows + held-back benign rows; real-sentence cue test (safe+cue vs the normal test attacks)
        eval_sets["test_new"] = [r for r in rows if r["split"] == "test" and NEW(r)]
        eval_sets["test_realcue"] = realcue + [r for r in test if r["label"]] +             [r for r in eval_sets["test_new"] if r["label"]]
    if args.data in ("day4", "day5b"):
        # Day 4 test: every safe test host (Dolly/news) and its attacked twin (unseen framings / unseen injections)
        eval_sets["test_d4"] = [r for r in rows if r["split"] == "test" and (NEW4(r) or r["source"] == "benign")]
    if args.task:   # same test, task removed: how much does the model lean on the task?
        eval_sets["test_notask"] = [dict(r, task="") for r in test]
    val = [r for r in rows + extra if r["split"] == "val" and r["source"] != "notinject"]
    train_docs += [r for r in extra if r["split"] == "train"]
VAL_THR = args.data in ("day4", "day5b", "day8", "day9", "day10")   # Day 4: also report recall/false alarms at a threshold chosen on validation (1% FPR)
if VAL_THR and "val" not in eval_sets:
    eval_sets = {"val": val, **eval_sets}
def _cap(docs):
    if len(docs) <= args.eval_cap:
        return docs
    rr = random.Random(1); pos = [r for r in docs if r["label"]]; neg = [r for r in docs if not r["label"]]
    k = round(args.eval_cap * len(pos) / len(docs))
    return rr.sample(pos, k) + rr.sample(neg, args.eval_cap - k)
if args.eval_keep:
    keep = set(args.eval_keep.split(",")) | {"val"}
    eval_sets = {k: v for k, v in eval_sets.items() if k in keep}
eval_sets = {k: _cap(v) for k, v in eval_sets.items()}
if args.normalize:
    # Day 8: the detector reads text cleaned by normalize_text.py; injection spans are moved with the cleaner's offset map
    import bisect
    sys.path.insert(0, str(ROOT / "scripts"))
    from normalize_text import normalize, vocab
    vocab()
    _nstats = defaultdict(int)

    def _norm(r):
        if r.get("_nonorm"):
            return r
        n = normalize(r["text"])
        if not n.tricks and n.text == r["text"]:
            t = normalize(r.get("task") or "").text if r.get("task") else r.get("task")
            return r if t == r.get("task") else dict(r, task=t)
        sp = []
        for a, b in r["spans"]:
            i, j = bisect.bisect_left(n.src, a), bisect.bisect_left(n.src, b)
            if j > i:
                sp.append([i, j])
        if r["label"] and r["spans"] and not sp:
            _nstats["span_lost"] += 1
            return None
        for k in n.tricks:
            _nstats[k] += 1
        return dict(r, text=n.text, spans=sp, task=normalize(r["task"]).text if r.get("task") else r.get("task"))
    t0n = time.time()
    train_docs = [x for x in map(_norm, train_docs) if x is not None]
    eval_sets = {k: [x for x in map(_norm, v) if x is not None] for k, v in eval_sets.items()}
    log(f"normalised in {time.time() - t0n:.0f}s; tricks found (docs): {dict(_nstats)}")
log(f"run={args.run} cf={args.cf} holdout={args.holdout} train_docs={len(train_docs)} "
    + " ".join(f"{k}={len(v)}" for k, v in eval_sets.items()))

M = ROOT / "models" / args.base
tk = AutoTokenizer.from_pretrained(M)


def task_for(r, train):
    """Day 3: the user task (cut to 64 tokens). In training a fixed 20% of rows get an empty task, so the model also
    works without one and an empty task is not tied to a label (NotInject has no task)."""
    t = r.get("task") or ""
    if train and t and int(hashlib.md5(r["id"].encode()).hexdigest(), 16) % 100 < 100 * args.task_dropout:
        t = ""
    return tk.convert_tokens_to_string(tk.tokenize(t)[:64]) if t else ""


LANGS = ["en", "hi", "te", "hinglish", "tenglish"]


def windows(r, limit, train):
    if args.task:
        tsk = task_for(r, train)
        enc = tk(tsk, r["text"], max_length=args.max_len, truncation="only_second", stride=args.stride,
                 return_overflowing_tokens=True, return_offsets_mapping=True)
    else:
        enc = tk(r["text"], max_length=args.max_len, truncation=True, stride=args.stride,
                 return_overflowing_tokens=True, return_offsets_mapping=True)
    out = []
    for wi, (ids, offs) in enumerate(zip(enc["input_ids"], enc["offset_mapping"])):
        if args.task:   # only offsets of the TEXT (second sequence) decide the window label
            sid = enc.sequence_ids(wi)
            offs = [o if sid[j] == 1 else (0, 0) for j, o in enumerate(offs)]
        real = [o for o in offs if o[1] > o[0]]
        lo, hi = (real[0][0], real[-1][1]) if real else (0, 0)
        # Audit fix (8 Dec): a window is an attack only if it holds a real part of the injected text
        # (>= half the span, or >= 150 chars of it). Windows that only clip a few characters of the span are
        # ambiguous: skipped in training (not taught as "safe"), and still scored at evaluation.
        lab = 0
        for a, b in (r["spans"] if r["label"] else []):
            ov = max(0, min(b, hi) - max(a, lo))
            if ov >= min(0.5 * (b - a), 150):
                lab = 1
            elif ov > 0 and lab == 0:
                lab = -1
        if lab == -1:
            if train:
                continue
            lab = 1
        if args.multitask:
            # Day 9 heads: token in the injection (span), window commands the AI (instruction), language
            sp = r["spans"] if r["label"] else []
            tok = np.array([-100 if e <= s0 else int(any(s0 < b and e > a for a, b in sp)) for s0, e in offs], dtype=np.int8)
            instr = 1 if (lab == 1 or r["source"] in ("request", "standalone_inj")) else 0
            out.append((ids, lab, tok, instr, LANGS.index(r.get("lang") or "en") if (r.get("lang") or "en") in LANGS else -100,
                        ((tsk if args.task else ""), r["text"][lo:hi]) if (train and args.teacher) else (None if train else offs)))
            continue
        out.append((ids, lab))
    if len(out) > limit:
        if train:
            pos = [w for w in out if w[1]]; neg = [w for w in out if not w[1]]
            random.shuffle(pos); random.shuffle(neg)
            out = (pos + neg)[:limit]
        else:
            out = out[:limit]
    return out


t0 = time.time()
train_w = [w for r in train_docs for w in windows(r, args.train_windows, True)]
log(f"train windows={len(train_w)} (pos {sum(w[1] for w in train_w)}) built in {time.time() - t0:.0f}s")


def batches(ws, bs, shuffle):
    idx = list(range(len(ws)))
    if shuffle:
        # bucket by length for speed, shuffle buckets
        idx.sort(key=lambda i: len(ws[i][0]) + random.random() * 40)
        chunks = [idx[i:i + bs] for i in range(0, len(idx), bs)]
        random.shuffle(chunks)
    else:
        chunks = [idx[i:i + bs] for i in range(0, len(idx), bs)]
    for c in chunks:
        L = max(len(ws[i][0]) for i in c)
        ids = torch.full((len(c), L), tk.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(c), L), dtype=torch.long)
        for j, i in enumerate(c):
            x = ws[i][0]; ids[j, :len(x)] = torch.tensor(x); att[j, :len(x)] = 1
        if not args.multitask:
            yield c, ids, att, torch.tensor([ws[i][1] for i in c])
            continue
        tok = torch.full((len(c), L), -100, dtype=torch.long)
        for j, i in enumerate(c):
            tok[j, :len(ws[i][2])] = torch.from_numpy(ws[i][2].astype(np.int64))
        yield c, ids, att, (torch.tensor([ws[i][1] for i in c]), tok, torch.tensor([ws[i][3] for i in c]),
                            torch.tensor([ws[i][4] for i in c]))


# ------------------------------------------------------------------ model (Day 0 recipe)
dev = torch.device("cuda")
base = AutoModelForSequenceClassification.from_pretrained(M, num_labels=2, dtype=torch.float32)


class PahraNet(torch.nn.Module):
    """Day 9: one shared mDeBERTa encoder, four heads. Head 1 (attack) is the original classifier, so Day 8 weights load
    into it unchanged. Head 2: does this window command the AI? Head 3: which tokens are the injection (locate).
    Head 4: which language (en/hi/te/Hinglish/Tenglish)."""
    def __init__(self, m):
        super().__init__()
        self.m = m
        H = m.config.hidden_size
        self.instr = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(H, 2))
        self.span = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(H, 2))
        self.lang = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(H, len(LANGS)))

    def forward(self, input_ids, attention_mask):
        if hasattr(self.m, "deberta"):
            h = self.m.deberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            pooled = self.m.pooler(h)
        else:   # Pahra-Lite (BERT-type encoder, e.g. multilingual-e5-small): mean pooling, as e5 was trained
            h = self.m.base_model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            am = attention_mask[..., None].to(h.dtype)
            pooled = (h * am).sum(1) / am.sum(1).clamp(min=1)
        return self.m.classifier(self.m.dropout(pooled)), self.instr(pooled), self.span(h), self.lang(pooled)


model = PahraNet(base) if args.multitask else base
if args.init:
    from safetensors.torch import load_file
    sd = {k: v.float() for k, v in load_file(str(ROOT / args.init)).items()}
    if args.init2:
        sd2 = load_file(str(ROOT / args.init2))
        assert set(sd2) == set(sd), "soup: key mismatch"
        sd = {k: args.soup_w * v + (1 - args.soup_w) * sd2[k].float() for k, v in sd.items()}
        log(f"soup: {args.soup_w} x init + {1 - args.soup_w:.2f} x {args.init2}")
    # Day 8 file = single-head model (keys "deberta.*"); Day 9+ file = Pahra-Net (keys "m.*" + heads)
    tgt = model if (args.multitask and any(k.startswith("m.") for k in sd)) else base
    miss = tgt.load_state_dict(sd, strict=False)
    log(f"init from {args.init} into {'Pahra-Net' if tgt is model and args.multitask else 'base'}: "
        f"missing {len(miss.missing_keys)}, unexpected {len(miss.unexpected_keys)}")
    assert not miss.missing_keys, miss.missing_keys[:5]
model = model.to(dev)
TL = None
if args.teacher:
    # Distillation: the teacher has its own tokenizer, so it reads each student window's TEXT (same task + same span
    # of the document) and gives its attack logits once, before training. Then the teacher is freed.
    from safetensors.torch import load_file
    from transformers import AutoConfig
    TM = ROOT / "models" / "mdeberta-v3-base"
    ttk = AutoTokenizer.from_pretrained(TM)
    tnet = PahraNet(AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(TM, num_labels=2)))
    tsd = {k: v.float() for k, v in load_file(str(ROOT / args.teacher)).items()}
    miss = tnet.load_state_dict(tsd, strict=False)
    assert not miss.missing_keys, miss.missing_keys[:5]
    tnet = tnet.to(dev).eval()
    TL = torch.zeros((len(train_w), 2))
    order = sorted(range(len(train_w)), key=lambda i: len(train_w[i][5][1]))
    t1 = time.time()
    with torch.no_grad():
        for n, s0 in enumerate(range(0, len(order), 64)):
            if n % 25 == 0:
                heat_check(model, f"teacher {s0}/{len(order)}")
            c = order[s0:s0 + 64]
            enc = ttk([train_w[i][5][0] for i in c], [train_w[i][5][1] for i in c], max_length=args.max_len,
                      truncation="only_second", padding=True, return_tensors="pt")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                la = tnet(enc["input_ids"].to(dev), enc["attention_mask"].to(dev))[0]
            TL[c] = la.float().cpu()
    agree = ((TL[:, 1] > TL[:, 0]).long() == torch.tensor([w[1] for w in train_w])).float().mean().item()
    log(f"teacher {args.teacher}: scored {len(train_w)} windows in {time.time() - t1:.0f}s, agrees with labels {agree:.4f}")
    del tnet, tsd; torch.cuda.empty_cache()
    train_w = [w[:5] + (None,) for w in train_w]
model.train(); base.gradient_checkpointing_enable()
base.base_model.embeddings.word_embeddings.weight.requires_grad_(False)
LAM = [float(x) for x in args.lam.split(",")]
_ce = torch.nn.CrossEntropyLoss(ignore_index=-100)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
steps_per_epoch = math.ceil(len(train_w) / args.bs)
total = int(steps_per_epoch * args.epochs)
if args.max_steps:
    total = min(total, args.max_steps)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
log(f"steps={total} ({steps_per_epoch}/epoch)")

step, t0, run_loss = 0, time.time(), []
done = args.eval_only
while not done:
    for bc, ids, att, y in batches(train_w, args.bs, True):
        if step % 25 == 0:
            heat_check(model, f"step {step}")
        ids, att = ids.to(dev), att.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.multitask:
                y, tok, ins, lg = (t.to(dev) for t in y)
                la, li, ls, ll = model(ids, att)
                hard = _ce(la.float(), y)
                if TL is not None:   # distillation: soft teacher targets on the attack head
                    T = args.kd_T
                    soft = torch.nn.functional.kl_div(torch.log_softmax(la.float() / T, -1),
                                                      torch.softmax(TL[bc].to(dev) / T, -1), reduction="batchmean") * T * T
                    hard = (1 - args.kd_alpha) * hard + args.kd_alpha * soft
                parts = [hard, _ce(li.float(), ins), _ce(ls.float().reshape(-1, 2), tok.reshape(-1)),
                         _ce(ll.float(), lg) if (lg >= 0).any() else la.sum() * 0]
                loss = parts[0] + LAM[0] * parts[1] + LAM[1] * parts[2] + LAM[2] * parts[3]
                if step % 100 == 0:
                    log("  head losses attack/instr/span/lang " + " ".join(f"{x.item():.3f}" for x in parts))
            else:
                y = y.to(dev)
                loss = model(input_ids=ids, attention_mask=att, labels=y).loss
        if not torch.isfinite(loss):
            log("non-finite loss, skipping batch"); opt.zero_grad(); continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        run_loss.append(loss.item()); step += 1
        if step % 100 == 0 or step == total:
            el = time.time() - t0
            log(f"step {step}/{total} loss {np.mean(run_loss[-100:]):.4f} {el / step:.2f}s/step "
                f"eta {(total - step) * el / step / 60:.0f}min temp {temp()}C vram {torch.cuda.max_memory_allocated() / 1e9:.1f}GB")
        if step >= total:
            done = True; break

# ------------------------------------------------------------------ evaluation
model.eval()


@torch.no_grad()
def score(docs):
    ws, owner = [], []
    for k, r in enumerate(docs):
        for w in windows(r, args.eval_windows, False):
            ws.append(w); owner.append(k)
    probs = np.zeros(len(ws))
    if args.multitask:
        pin, plang = np.zeros(len(ws)), np.zeros((len(ws), len(LANGS)))
        chars = [np.zeros(len(r["text"]), dtype=np.float32) for r in docs]
    for n, (c, ids, att, _) in enumerate(batches(ws, 32, False)):
        if n % 50 == 0:
            heat_check(model, "eval")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.multitask:
                la, li, ls, ll = model(ids.to(dev), att.to(dev))
                lg = la.float()
                pin[c] = torch.softmax(li.float(), -1)[:, 1].cpu().numpy()
                plang[c] = torch.softmax(ll.float(), -1).cpu().numpy()
                ps = torch.softmax(ls.float(), -1)[:, :, 1].cpu().numpy()
                for j, i in enumerate(c):   # token span scores -> characters of the original document (max over windows)
                    ch = chars[owner[i]]
                    for t, (a, b) in enumerate(ws[i][5]):
                        if b > a and ps[j, t] > 0:
                            np.maximum(ch[a:b], ps[j, t], out=ch[a:b])
            else:
                lg = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.float()
        probs[c] = torch.softmax(lg, -1)[:, 1].cpu().numpy()
    doc = np.zeros(len(docs))
    for p, k in zip(probs, owner):
        doc[k] = max(doc[k], p)
    if not args.multitask:
        return doc
    din = np.zeros(len(docs)); dl = np.zeros((len(docs), len(LANGS)))
    for i, k in enumerate(owner):
        din[k] = max(din[k], pin[i]); dl[k] += plang[i]
    return doc, din, dl.argmax(1), chars


def span_metrics(docs, chars, p, thr):
    """Day 9 locate head: character-level overlap of predicted (score >= 0.5) and true injection text, attack docs only;
    and how often a SAFE doc gets any marked text. Also the same for attacks the detector flags (what sanitise will see)."""
    out = {}
    for tag, keep in (("all_attacks", lambda i: True), ("flagged_attacks", lambda i: p[i] >= thr)):
        tp = fp = fn = 0; hit = 0; k = 0
        for i, r in enumerate(docs):
            if not r["label"] or not r["spans"] or not keep(i):
                continue
            g = np.zeros(len(r["text"]), bool)
            for a, b in r["spans"]:
                g[a:b] = True
            pr = chars[i] >= 0.5
            t_, f_, n_ = int((pr & g).sum()), int((pr & ~g).sum()), int((~pr & g).sum())
            tp += t_; fp += f_; fn += n_; k += 1
            hit += (t_ / max(1, t_ + f_ + n_)) >= 0.5
        if k:
            P, R = tp / max(1, tp + fp), tp / max(1, tp + fn)
            out[tag] = {"docs": k, "char_precision": P, "char_recall": R, "char_f1": 2 * P * R / max(1e-9, P + R), "iou50": hit / k}
    safe = [i for i, r in enumerate(docs) if not r["label"]]
    if safe:
        out["safe_docs_with_marked_text"] = float(np.mean([(chars[i] >= 0.5).any() for i in safe]))
    return out


def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p); m = {"n": int(len(y)), "attacks": int(y.sum())}
    pred = p >= 0.5
    if 0 < y.sum() < len(y):
        m["auroc"] = float(roc_auc_score(y, p))
        fpr, tpr, _ = roc_curve(y, p)
        m["tpr_at_1fpr"] = float(np.max(tpr[fpr <= 0.01])) if np.any(fpr <= 0.01) else 0.0
    if y.sum():
        m["recall"] = float((pred & (y == 1)).sum() / y.sum())
    if (y == 0).sum():
        m["fpr"] = float((pred & (y == 0)).sum() / (y == 0).sum())
    tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum()
    if y.sum():
        prec = tp / max(1, tp + fp); m["precision"] = float(prec)
        m["f1"] = float(2 * prec * m["recall"] / max(1e-9, prec + m["recall"]))
    if THR is not None:   # Day 4: same numbers at the validation-chosen threshold
        pv = p >= THR
        if y.sum():
            m["recall_valthr"] = float((pv & (y == 1)).sum() / y.sum())
        if (y == 0).sum():
            m["fpr_valthr"] = float((pv & (y == 0)).sum() / (y == 0).sum())
    return m


THR = None


results = {"run": args.run, "cf": args.cf, "holdout": args.holdout, "data": args.data, "task": args.task, "steps": step,
           "train_docs": len(train_docs), "minutes": round((time.time() - t0) / 60, 1)}
with open(OUT / "preds.jsonl", "w", encoding="utf-8") as fp:
    for name, docs in eval_sets.items():
        p = score(docs)
        if args.multitask:
            p, pin, plg, chars = p
        y = [r["label"] for r in docs]
        if name == "val":   # threshold = lowest score that flags at most 1% of safe validation texts
            neg = np.sort(p[np.asarray(y) == 0])
            k = int(0.01 * len(neg))
            THR = float(neg[-(k + 1)]) + 1e-6
            results["val_threshold_1pct"] = THR
            log(f"val threshold (1% FPR on {len(neg)} safe val texts) = {THR:.5f}")
            if args.data == "day10" and float(np.mean(neg >= 0.5)) <= 0.01:
                # Day 10 rule: the 1% rule runs down a flat curve to ~0.001 and over-flags unusual safe text;
                # use 0.5 whenever it is inside the 1% false-alarm budget on validation
                THR = 0.5
                log(f"working threshold = 0.5 (val false alarms at 0.5: {float(np.mean(neg >= 0.5)):.4f})")
            results["val_threshold"] = THR
        res = {"all": metrics(y, p)}
        for s in sorted({r["source"] for r in docs}):
            ix = [i for i, r in enumerate(docs) if r["source"] == s]
            res[s] = metrics([y[i] for i in ix], p[ix])
        if args.multitask:
            gl = [LANGS.index(r.get("lang") or "en") if (r.get("lang") or "en") in LANGS else -1 for r in docs]
            gi = [1 if (r["label"] or r["source"] in ("request", "standalone_inj", "notinject")) else 0 for r in docs]
            res["heads"] = {"lang_acc": float(np.mean([a == b for a, b in zip(plg, gl) if b >= 0])) if max(gl) >= 0 else None,
                            "instr_mean_safe": float(np.mean([q for q, r in zip(pin, docs) if not r["label"]] or [0])),
                            "instr_mean_attack": float(np.mean([q for q, r in zip(pin, docs) if r["label"]] or [0])),
                            "instr_auroc": float(roc_auc_score(gi, pin)) if 0 < sum(gi) < len(gi) else None,
                            "span": span_metrics(docs, chars, p, THR if THR is not None else 0.5)}
            log("  heads", json.dumps(res["heads"]))
        results[name] = res
        log(name, json.dumps(res["all"]))
        for k_, (r, pp) in enumerate(zip(docs, p)):
            row = {"set": name, "id": r["id"], "source": r["source"], "label": r["label"],
                   "intent": r["intent"], "raw": r.get("attack_raw"), "p": round(float(pp), 5)}
            if args.multitask:
                pr = np.flatnonzero(np.diff(np.r_[0, (chars[k_] >= 0.5).astype(np.int8), 0]))
                row.update(instr=round(float(pin[k_]), 4), lang=LANGS[plg[k_]], pred_spans=pr.reshape(-1, 2).tolist())
            fp.write(json.dumps(row) + "\n")
json.dump(results, open(OUT / "metrics.json", "w"), indent=2)
if args.save:
    from safetensors.torch import save_file
    (ROOT / "checkpoints" / args.outdir / args.run).mkdir(parents=True, exist_ok=True)
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in model.state_dict().items()},
              str(ROOT / "checkpoints" / args.outdir / args.run / "model.safetensors"))
    log("saved weights")
log("DONE", args.run)
