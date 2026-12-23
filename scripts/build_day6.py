"""Day 6 (part 1): translate English rows to Hindi and Telugu with IndicTrans2-1B, span-safe.

Selection (fixed, seed-free: decided by md5 of ids, so a re-run picks the same rows):
  * evaluation rows (val + test) of AgentDojo, BIPIA, InjecAgent, NotInject and the Day 5b val rows: ALL, in BOTH languages
    (same rows in both, so Hindi and Telugu results are comparable);
  * benign news val/test: a fixed sample of hosts + their Day 4 attacked twins, in both languages;
  * training rows of AgentDojo / BIPIA / InjecAgent (Day 3 + Day 5b): split between the languages by md5(id) parity
    (half to Hindi, half to Telugu: more different content for the same translation time);
  * benign news train: a fixed sample of hosts + their Day 4 attacked twins (by host), and a sample of Day 5b task swaps
    whose text is benign news (news is long, so it is sampled).
A translated row keeps the split, group, label, intent and source of its original; id = <orig>~hi / ~te.

Use:  python build_day6.py --plan               (counts only, no model)
      python build_day6.py --lang hi|te         (translate; resumable: sentence cache in cache/translate/)
"""
import argparse, hashlib, json, re, sys, time
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from translate_indic import Translator, translate_row, units, cut

ROOT = Path(__file__).resolve().parents[1]
U = ROOT / "data" / "unified"
OUT = ROOT / "results" / "day6"
FLORES = {"hi": "hin_Deva", "te": "tel_Telu"}
SCRIPT = {"hi": re.compile(r"[ऀ-ॿ]"), "te": re.compile(r"[ఀ-౿]")}
AGENT = ("agentdojo", "bipia", "injecagent")
N_BENIGN = {"train": 1200, "val": 150, "test": 150}     # benign news hosts (train is split between the two languages)
N_SWAP_NEWS = 600                                        # Day 5b train task swaps on news text (split between languages)
md5 = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16)


def load(f):
    return [json.loads(l) for l in open(U / f, encoding="utf-8")]


def select():
    d3, d4, d5 = load("day3.jsonl"), load("day4.jsonl"), load("day5b.jsonl")
    sel = {"hi": [], "te": []}
    both = lambda r: (sel["hi"].append(r), sel["te"].append(r))
    half = lambda r, key: sel["hi" if md5(key) % 2 == 0 else "te"].append(r)
    # benign hosts: fixed sample by md5 rank inside each split
    hosts = {}
    for sp, n in N_BENIGN.items():
        b = sorted((r for r in d3 if r["source"] == "benign" and r["split"] == sp), key=lambda r: md5(r["id"]))
        hosts.update({r["id"]: r for r in b[:n]})
    for r in d3:
        if r["source"] in AGENT + ("notinject",):
            (both(r) if r["split"] != "train" else half(r, r["id"]))
        elif r["id"] in hosts:
            (both(r) if r["split"] != "train" else half(r, r["id"]))
    for r in d4:                                    # attacked twins follow their host (same language, same split)
        if r.get("host") in hosts:
            (both(r) if r["split"] != "train" else half(r, r["host"]))
    news_swaps = sorted((r for r in d5 if r["split"] == "train" and r["source"] == "benign"), key=lambda r: md5(r["id"]))
    keep_swaps = {r["id"] for r in news_swaps[:N_SWAP_NEWS]}
    for r in d5:
        if r["split"] != "train":
            both(r)
        elif r["source"] != "benign" or r["id"] in keep_swaps:
            half(r, r["id"])
    return sel


def sentences(rows):
    s = []
    for r in rows:
        for p, _ in cut(r):
            s += [t for k, t in units(p) if k == "tr"]
        if r.get("task"):
            s += [t for k, t in units(r["task"]) if k == "tr"]
    return s


# ------------------------------------------------------------------ laptop safety (same limits as training)
def make_guard(log):
    import pynvml, psutil
    pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
    state = {"emerg": 0, "hot": 0, "maxt": 0}

    def temp():
        try:
            return pynvml.nvmlDeviceGetTemperature(h, 0)
        except Exception:
            return None

    def guard():
        t = temp()
        if t is None or t >= 90:
            state["emerg"] += 1
            log(f"WARNING gpu temp={t} ({state['emerg']}/3)")
            if state["emerg"] >= 3:
                (ROOT / "results" / "EMERGENCY_STOP").write_text(f"{time.ctime()} day6 translate: gpu temp={t}")
                log("EMERGENCY STOP (sentence cache is saved; re-run continues)"); sys.exit(3)
            time.sleep(20); return
        state["emerg"] = 0; state["maxt"] = max(state["maxt"], t)
        if t >= 86:
            state["hot"] += 1
            while True:
                time.sleep(20); t = temp()
                if t is not None and t <= 72:
                    break
                if t is None or t >= 90:
                    return guard()
        b = psutil.sensors_battery()
        if b is not None and not b.power_plugged and b.percent < 40:
            log(f"ON BATTERY {b.percent}%: pausing until charger is plugged in")
            while True:
                time.sleep(30); b = psutil.sensors_battery()
                if b is None or b.power_plugged:
                    break
            log("charger back, resuming")
    return guard, state


# ------------------------------------------------------------------ checks on a translated row
def row_checks(src, new, lang):
    """Problems that make a row unusable ('drop') or worth counting ('note')."""
    drop, note = [], []
    if src["spans"] and (len(new["spans"]) != len(src["spans"]) or any(b - a < 3 for a, b in new["spans"])):
        drop.append("span_lost")
    if re.search(r"(\b\S+\b)(?:\s+\1\b){5,}", new["text"]):
        drop.append("repetition")
    if src["text"] != new["text"]:
        tr_chars = len(SCRIPT[lang].findall(new["text"]))
        if tr_chars == 0:
            drop.append("no_target_script")
    else:
        note.append("unchanged")          # nothing translatable (code / table / ids only)
    for a, b in new["spans"]:
        if not SCRIPT[lang].search(new["text"][a:b]):
            note.append("span_not_translated")
    if src.get("task") and new.get("task") == src["task"]:
        note.append("task_not_translated")
    return drop, note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--lang", choices=["hi", "te"])
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N rows of a spread sample, output *_smoke")
    ap.add_argument("--chunk", type=int, default=250, help="rows per translation call (cache is written after each)")
    args = ap.parse_args()
    sel = select()
    if args.plan:
        for lang, rows in sel.items():
            c = Counter((r["source"], r["split"], r["label"]) for r in rows)
            s = sentences(rows)
            print(lang, len(rows), "rows,", len(set(s)), "unique sentences,", sum(map(len, set(s))), "chars")
            for k in sorted(c):
                print("   ", k, c[k])
        ids = [r["id"] for rows in sel.values() for r in rows if r["split"] == "train"]
        print("train rows in both languages:", len(ids) - len(set(ids)))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / f"translate_{args.lang}.log", "a", encoding="utf-8")

    def log(*a):
        s = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    stop = ROOT / "results" / "EMERGENCY_STOP"
    if stop.exists():
        log("EMERGENCY_STOP flag present - not starting"); sys.exit(3)
    rows = sel[args.lang]
    # evaluation rows first, then train; inside, by id (stable order)
    rows.sort(key=lambda r: (r["split"] == "train", r["id"]))
    tag = ""
    if args.limit:
        rows = sorted(rows, key=lambda r: md5("smoke" + r["id"]))[:args.limit]; tag = "_smoke"
    guard, gst = make_guard(log)
    tr = Translator(FLORES[args.lang], batch=24)
    tr.max_batch, tr.tok_budget, tr.on_batch = 32, 2048, guard     # 14 Dec speed test: 5.5 sent/s, 4.6 GB VRAM
    log(f"start {args.lang}: {len(rows)} rows, {len(set(sentences(rows)))} unique sentences, {len(tr.mem)} already cached")
    t0, done_s = time.time(), 0
    out, stats = [], Counter()
    for i in range(0, len(rows), args.chunk):
        part = rows[i:i + args.chunk]
        s = sentences(part)
        new_s = len({x for x in s if x not in tr.mem})
        tr.many(s)
        done_s += new_s
        for r in part:
            n = translate_row(r, tr)
            drop, note = row_checks(r, n, args.lang)
            for x in drop + note:
                stats[x] += 1
            if drop:
                continue
            n.update(id=f"{r['id']}~{args.lang}", lang=args.lang, orig_id=r["id"], flags=list(r.get("flags") or []) + ["d6_mt"])
            if note:
                n["mt_notes"] = sorted(set(note))
            out.append(n)
        el = time.time() - t0
        log(f"rows {min(i + args.chunk, len(rows))}/{len(rows)}  new sentences {done_s}  {done_s / max(el, 1):.2f}/s  "
            f"retried {tr.retried} lost {tr.lost}  heat pauses {gst['hot']} max {gst['maxt']}C  {el / 60:.0f} min")
    with open(U / f"day6_mt_{args.lang}{tag}.jsonl", "w", encoding="utf-8") as f:
        for n in out:
            f.write(json.dumps(n, ensure_ascii=False) + "\n")
    summ = {"lang": args.lang, "rows_in": len(rows), "rows_out": len(out), "checks": dict(stats),
            "entity_retries": tr.retried, "entity_lost": tr.lost, "heat_pauses": gst["hot"], "max_temp": gst["maxt"],
            "minutes": (time.time() - t0) / 60}
    json.dump(summ, open(OUT / f"translate_{args.lang}{tag}.json", "w"), indent=1)
    log("DONE", json.dumps(summ))


if __name__ == "__main__":
    main()
