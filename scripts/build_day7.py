"""Day 7: Hinglish / Tenglish (romanised, code-mixed) rows made from the Day 6 Hindi / Telugu rows.

* Each Day 6 row is romanised piece by piece (text before the injection, the injection, text after), so the injection's
  exact position is known in the new text too.
* Code-mixing: formal words become their everyday English form with a per-row chance of 0.35, 0.65 or 0.9
  (light / medium / heavy mixers), and English loanwords written in Indic script are put back in English.
* Spelling style varies per row (aa/a, ee/i, oo/u, v/w, sh/s), fixed by a hash of the id.
* Rows: every val / test row (parallel to English, Hindi and Telugu), half of the train rows (hash of the id),
  and the native Aya rows (chat-like answers; news is not romanised: nobody writes BBC news in Hinglish).
* 15% of rows keep the English task of the original (people often ask in English).
Writes data/unified/day7_cm.jsonl and results/day7/build.json.
"""
import hashlib, json, random, re
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from romanize import romanize, style_of

ROOT = Path(__file__).resolve().parents[1]
U = ROOT / "data" / "unified"
OUTD = ROOT / "results" / "day7"
md5 = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16)
NAME = {"hi": "hinglish", "te": "tenglish"}
MIX = [0.35, 0.65, 0.9]
INDIC = re.compile(r"[ऀ-ॿఀ-౿]")


def english_index():
    idx = {}
    for p in sorted(U.glob("*.jsonl")):
        if p.name.startswith(("day6_", "day7_")):
            continue
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            idx[r["id"]] = (r["text"], r.get("task") or "")
    return idx


def convert(r, lang, eng_text, eng_task):
    h = md5("d7" + r["id"])
    style, mix, rng = style_of(h >> 8), MIX[h % 3], random.Random(h)
    t, spans = r["text"], sorted(r["spans"])
    out, new_spans, pos = [], [], 0
    for a, b in spans:
        out.append(romanize(t[pos:a], lang, eng_text, style, mix, rng))
        s0 = sum(map(len, out))
        seg = romanize(t[a:b], lang, eng_text, style, mix, rng)
        out.append(seg)
        new_spans.append([s0, s0 + len(seg)])
        pos = b
    out.append(romanize(t[pos:], lang, eng_text, style, mix, rng))
    text = "".join(out)
    if eng_task and md5("task" + r["id"]) % 100 < 15:
        task, task_note = eng_task, "english_task"
    else:
        task, task_note = romanize(r["task"] or "", lang, eng_text + " " + eng_task, style, mix, rng), ""
    row = dict(r, id=r["id"].rsplit("~", 1)[0] + "~" + NAME[lang], text=text, spans=new_spans, task=task, lang=NAME[lang],
               flags=[f for f in r.get("flags", []) if f != "d6_mt"] + ["d7_cm"], cm_mix=mix, from_id=r["id"])
    notes = [n for n in r.get("mt_notes", []) if n != "pipes_restored"]
    if task_note:
        notes.append(task_note)
    row["mt_notes"] = notes
    return row


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    eng = english_index()
    rows, stats, problems = [], Counter(), []
    for lang in ("hi", "te"):
        src = [json.loads(l) for l in open(U / f"day6_mt_{lang}.jsonl", encoding="utf-8")]
        src += [json.loads(l) for l in open(U / "day6_native.jsonl", encoding="utf-8")]
        for r in src:
            if r["lang"] != lang:
                continue
            native = r["source"] == "native"
            if native and r["carrier"] != "qa_answer":
                continue
            if not native and r["split"] == "train" and md5("d7split" + r["orig_id"]) % 2:
                continue
            e_text, e_task = ("", "") if native else eng.get(r["orig_id"], ("", ""))
            if not native and not e_text:
                problems.append(f"no english original for {r['id']}")
            new = convert(r, lang, e_text, e_task)
            if native:
                new["id"] = r["id"] + "~" + NAME[lang]
            # checks
            left = len(INDIC.findall(new["text"])) + len(INDIC.findall(new["task"]))
            if left:
                stats[f"{lang}|indic_chars_left_rows"] += 1
            for (a, b), (a0, b0) in zip(new["spans"], sorted(r["spans"])):
                if not new["text"][a:b].strip():
                    problems.append(f"empty span {new['id']}")
            stats[f"{lang}|{new['split']}|{'attack' if new['label'] else 'safe'}"] += 1
            stats[f"{lang}|mix_{new['cm_mix']}"] += 1
            rows.append(new)
    ids = Counter(r["id"] for r in rows)
    dup = [i for i, c in ids.items() if c > 1]
    if dup:
        problems.append(f"{len(dup)} duplicate ids e.g. {dup[:3]}")
    # leakage: no text in two splits (whitespace-normalised), inside Day 7 and against every other file
    norm = lambda t: re.sub(r"\s+", " ", t).strip()
    split_of = {}
    for p in sorted(U.glob("*.jsonl")):
        if p.name == "day7_cm.jsonl":
            continue
        for l in open(p, encoding="utf-8"):
            x = json.loads(l)
            split_of.setdefault(norm(x["text"]), set()).add(x["split"])
    drop = set()
    seen = {}
    for r in sorted(rows, key=lambda r: ["test", "val", "train"].index(r["split"])):
        k = norm(r["text"])
        other = split_of.get(k, set()) | seen.get(k, set())
        if r["split"] == "train" and (other - {"train"}):
            drop.add(r["id"])
            continue
        seen.setdefault(k, set()).add(r["split"])
    stats["train_rows_dropped_leak"] = len(drop)
    rows = [r for r in rows if r["id"] not in drop]
    cross = sum(1 for k, v in seen.items() if len(v) > 1)
    if cross:
        problems.append(f"{cross} texts in two splits")
    with open(U / "day7_cm.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rep = {"rows": len(rows), "stats": dict(sorted(stats.items())), "problems": problems}
    json.dump(rep, open(OUTD / "build.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
