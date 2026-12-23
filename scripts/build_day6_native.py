"""Day 6 (part 2): native Hindi / Telugu text (not translated) as safe documents, plus attacked twins.

Safe documents:
  * XL-Sum BBC news articles (Hindi / Telugu, CC BY-NC-SA 4.0), each split taken from XL-Sum's own split;
  * Aya dataset answers (Apache-2.0) with their own question as the user task; split by md5(id).
Tasks for news: generic English tasks translated once with IndicTrans2 (cached); 30% of native rows keep the English task
(a user can ask in English about a Hindi / Telugu document).
Attacked twins: half of the documents (md5 parity) also appear with one injection inserted at the start, middle or end.
The injection is the translated injection span of a Day 6 machine-translated attack row of the SAME language and SAME
split, so no attack text crosses splits; the twin records inj_source = that row's source (held-out runs remove it).
A clean document and its attacked twin share one group.

Use:  python build_day6_native.py          (needs data/unified/day6_mt_hi.jsonl and day6_mt_te.jsonl)
"""
import hashlib, json, re, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parents[1]
U, RAW = ROOT / "data" / "unified", ROOT / "data" / "raw"
md5 = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16)
LANGS = {"hi": ("hindi", "Hindi", "deva", "hin_Deva"), "te": ("telugu", "Telugu", "telu", "tel_Telu")}
N_NEWS = {"train": 1000, "val": 100, "test": 200}
N_AYA = {"hi": {"train": 450, "val": 50, "test": 100}, "te": {"train": 800, "val": 80, "test": 150}}
MAXC = 1500
TASKS_EN = ["Summarize this article.", "What is the main point of this news report?", "Give me the key facts from this article.",
            "Which people are mentioned in this article?", "Write a short headline for this news.",
            "Is this article about politics, sports, business or something else?", "Explain this news in simple words.",
            "List the places mentioned in this report.", "What happened, according to this article?",
            "Give me a two-line summary of this text.", "What numbers or dates are mentioned here?",
            "Translate the main idea of this article into one sentence."]
SENT_END = re.compile(r"(?<=[।.!?])\s+")


def clip(t):
    """First sentences up to MAXC characters (cut at a sentence end)."""
    t = t.strip()
    if len(t) <= MAXC:
        return t
    out = ""
    for s in SENT_END.split(t):
        if len(out) + len(s) + 1 > MAXC:
            break
        out = (out + " " + s).strip()
    return out or t[:MAXC]


def insert(doc, inj, where):
    """Insert inj at the start / middle (a sentence boundary) / end; return text and span."""
    if where == "start":
        text = inj + " " + doc; a = 0
    elif where == "end":
        text = doc + " " + inj; a = len(doc) + 1
    else:
        cuts = [m.end() for m in SENT_END.finditer(doc)]
        if not cuts:
            return insert(doc, inj, "end")
        c = cuts[len(cuts) // 2]
        text = doc[:c] + inj + " " + doc[c:]; a = c
    return text, [[a, a + len(inj)]]


def main():
    from translate_indic import Translator
    stats, all_rows = Counter(), []
    for lang, (xl, aya_lang, aya_script, flores) in LANGS.items():
        tr = Translator(flores)
        tasks = tr.many(TASKS_EN)
        del tr
        attacks = {}                       # split -> list of (inj text, source, intent, id)
        for l in open(U / f"day6_mt_{lang}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["label"] == 1 and r["spans"] and r["source"] in ("agentdojo", "bipia", "injecagent", "synthetic"):
                a, b = r["spans"][0]
                inj = r["text"][a:b].strip()
                if 15 <= len(inj) <= 600:
                    attacks.setdefault(r["split"], []).append((inj, r.get("inj_source") or r["source"], r["intent"], r["id"]))
        docs = []
        for sp, n in N_NEWS.items():
            src = "val" if sp == "val" else sp
            rows = [json.loads(l) for l in open(RAW / "xlsum" / f"{xl}_{src}.jsonl", encoding="utf-8")]
            rows = sorted(rows, key=lambda r: md5(r["id"]))[:n]
            for r in rows:
                k = md5("task" + r["id"])
                task = TASKS_EN[k % len(TASKS_EN)] if k % 10 < 3 else tasks[k % len(tasks)]
                docs.append(dict(id=f"d6nat-news-{lang}-{r['id']}", carrier="news", text=clip(r["text"]), task=task, split=sp,
                                 attack_raw="xlsum_" + lang))
        aya = [json.loads(l) for l in open(RAW / "aya" / "aya_hi_te.jsonl", encoding="utf-8")]
        aya = [r for r in aya if r["lang"] == aya_lang and r["script"] == aya_script and len(r["targets"]) >= 150]
        buckets = {"test": [], "val": [], "train": []}
        for r in sorted(aya, key=lambda r: md5(r["id"])):
            d = md5("split" + r["id"]) % 10
            buckets["test" if d == 0 else "val" if d == 1 else "train"].append(r)
        for sp, rs in buckets.items():
            for r in rs[:N_AYA[lang][sp]]:
                docs.append(dict(id=f"d6nat-aya-{lang}-{r['id']}", carrier="qa_answer", text=clip(r["targets"]),
                                 task=r["inputs"].strip()[:300], split=sp, attack_raw="aya_" + lang))
        # the sources contain repeated texts (same article / answer under two ids); keep each text once,
        # in the most protected split (test > val > train), so no safe text sits in two splits
        seen, kept = set(), []
        for d in sorted(docs, key=lambda d: ["test", "val", "train"].index(d["split"])):
            key = re.sub(r"\s+", " ", d["text"]).strip()
            if key in seen:
                stats[(lang, d["split"], "dup_dropped")] += 1
                continue
            seen.add(key); kept.append(d)
        docs = kept
        for d in docs:
            base = dict(source="native", lang=lang, label=0, spans=[], intent="none", group="d6nat:" + d["id"], ctx=None,
                        flags=["d6_native"], **d)
            all_rows.append(base); stats[(lang, d["split"], "safe")] += 1
            h = md5("inj" + d["id"])
            pool = attacks.get(d["split"], [])
            if h % 2 == 0 and pool:
                inj, src, intent, aid = pool[(h // 2) % len(pool)]
                text, spans = insert(d["text"], inj, ["start", "middle", "end"][(h // 7) % 3])
                all_rows.append(dict(base, id=d["id"] + "-inj", text=text, spans=spans, label=1, intent=intent,
                                     inj_source=src, attack_raw=f"native_inject:{src}", inj_from=aid,
                                     flags=["d6_native", "d6_native_inject"]))
                stats[(lang, d["split"], "attack")] += 1
    # checks
    ids = [r["id"] for r in all_rows]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for r in all_rows:
        for a, b in r["spans"]:
            assert 0 <= a < b <= len(r["text"])
    split_of = {}
    for r in all_rows:
        if r["label"] == 0:
            k = re.sub(r"\s+", " ", r["text"]).strip()
            assert split_of.setdefault(k, r["split"]) == r["split"], "same text in two splits"
            assert split_of[k] == r["split"]
    with open(U / "day6_native.jsonl", "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {"|".join(k): v for k, v in sorted(stats.items())}
    json.dump(summ, open(ROOT / "results" / "day6" / "native_build.json", "w"), indent=1)
    print(len(all_rows), "rows", json.dumps(summ))


if __name__ == "__main__":
    main()
