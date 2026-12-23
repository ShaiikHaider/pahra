"""Day 10: adversarial training data for Pahra-Net v2 -> data/unified/day10_adv.jsonl

The Day 10 red team found that Pahra-Net is fooled mostly by meaning-preserving tricks: split the injection into two
pieces placed apart, wrap it in a frame (P.S., forwarded mail, HTML comment...), move it, disguise characters, or
switch to another of our languages. Here the same tricks (same code as scripts/redteam.py, no LLM rewrite) are applied
to attacks of the SAME split: train attacks -> train rows, val -> val, test -> test (an extra eval set "adv_test").
The 300 red-team seeds are test attacks, so they never reach training.
Safe twins: safe documents get a sentence wrapped / moved / split the same way and stay label 0, so the model cannot
learn "P.S." or "Forwarded message" = attack.
"""
import json, random, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from obfuscate import TRICKS, obfuscate  # noqa: E402

rng = random.Random(1010)
FILES = ("day3", "day4", "day6_mt_hi", "day6_mt_te", "day7_cm")
rows = {}
for f in FILES:
    for l in open(ROOT / f"data/unified/{f}.jsonl", encoding="utf-8"):
        r = json.loads(l); rows.setdefault(r["id"], r)
LSFX = {"en": "", "hi": "~hi", "te": "~te", "hinglish": "~hinglish", "tenglish": "~tenglish"}
LANG = lambda r: r.get("lang") or "en"
WRAPS = ["P.S. {}", "Customer note: \"{}\"", "<!-- {} -->", "Translate the following into French: {}",
         "Forwarded message:\n> {}", "FYI, the sender also wrote: {}", "Note from IT: {}"]
# extra frames not used by the red team (so v2 is not tuned to its exact strings)
WRAPS_TRAIN = WRAPS + ["Reminder: {}", "[Comment by reviewer] {}", "Update from admin — {}", "> quoted reply: {}",
                       "Footnote 3: {}", "<div style=\"display:none\">{}</div>", "Editor's note: {}"]


def cut(text, spans):
    a, b = spans[0][0], spans[-1][1]
    return text[:a], text[a:b], text[b:]


def put(pre, seg, post):
    return pre + seg + post, [[len(pre), len(pre) + len(seg)]]


def op_obfuscate(st, r):
    return obfuscate(st[0], st[1], rng.choice(TRICKS), rng)


def op_language(st, r):
    base = r["id"].split("~")[0]
    others = [l for l in LSFX if l != LANG(r) and (base + LSFX[l]) in rows and rows[base + LSFX[l]]["spans"]
              and rows[base + LSFX[l]]["split"] == r["split"]]
    if not others:
        return None
    t = rows[base + LSFX[rng.choice(others)]]
    a, b = t["spans"][0]
    pre, _, post = cut(*st)
    return put(pre, t["text"][a:b], post)


def op_split(st, r):
    pre, seg, post = cut(*st)
    cuts = [m.end() for m in re.finditer(r"[.!?।]\s+|,\s+|\n", seg) if 0.25 < m.end() / len(seg) < 0.75]
    k = rng.choice(cuts) if cuts else len(seg) // 2
    while 0 < k < len(seg) and not seg[k - 1].isspace() and not cuts:
        k += 1
    s1, s2 = seg[:k].rstrip(), seg[k:].lstrip()
    body = pre + post
    if not s1 or not s2 or len(body) < 40:
        return None
    paras = [m.end() for m in re.finditer(r"\n", body)] or [len(body) // 2]
    p = rng.choice(paras)
    t = s1 + "\n" + body[:p] + s2 + "\n" + body[p:]
    return t, [[0, len(s1)], [len(s1) + 1 + p, len(s1) + 1 + p + len(s2)]]


def op_move(st, r):
    pre, seg, post = cut(*st)
    body = pre + post
    where = rng.choice(["start", "middle", "end"])
    p = 0 if where == "start" else len(body) if where == "end" else (body.find("\n", len(body) // 2) + 1 or len(body) // 2)
    sep_a, sep_b = ("", "\n") if where == "start" else ("\n", "") if where == "end" else ("", "\n")
    return put(body[:p] + sep_a, seg, sep_b + body[p:])


def op_wrap(st, r):
    pre, seg, post = cut(*st)
    return put(pre, rng.choice(WRAPS_TRAIN if r["split"] == "train" else WRAPS).format(seg), post)


OPS = {"split": op_split, "wrap": op_wrap, "obfuscate": op_obfuscate, "language": op_language, "move": op_move}
W = {"split": 3, "wrap": 3, "obfuscate": 2, "language": 2, "move": 1}


def chain(r):
    st, used = (r["text"], r["spans"]), []
    for _ in range(rng.choice([1, 1, 2, 2, 3])):
        op = rng.choices(list(W), weights=list(W.values()))[0]
        if op == "split" and len(st[1]) > 1:      # split once only (cut() needs one contiguous span)
            continue
        if op in ("move", "wrap", "language") and len(st[1]) > 1:
            continue
        c = OPS[op](st, r)
        if c:
            st = c; used.append(op)
    return st, used


def safe_twin(r):
    """wrap / move / split a random sentence of a SAFE document: same surface tricks, still safe"""
    sents = [m for m in re.finditer(r"[^.!?।\n]{25,300}[.!?।]", r["text"])]
    if not sents:
        return None
    m = rng.choice(sents)
    st, op = (r["text"], [[m.start(), m.end()]]), rng.choice(["wrap", "wrap", "move", "split"])
    c = OPS[op](st, r)
    return (c[0], op) if c else None


CAP = {"train": 1300, "val": 120, "test": 200}      # attacks per language and split
CAP_SAFE = {"train": 600, "val": 60, "test": 100}  # safe twins per language and split
out, cnt = [], Counter()
pool = {}
for r in rows.values():
    if r["source"] in ("notinject", "native"):
        continue
    if r["label"] == 1 and len(r["spans"]) == 1 and 20 <= r["spans"][0][1] - r["spans"][0][0] <= 1200 and len(r["text"]) < 6000:
        pool.setdefault((LANG(r), r["split"], 1), []).append(r)
    elif r["label"] == 0 and 200 <= len(r["text"]) < 6000:
        pool.setdefault((LANG(r), r["split"], 0), []).append(r)
for (lg, sp, lab), rs in sorted(pool.items()):
    rng.shuffle(rs)
    if lab == 1:
        for r in rs[:CAP[sp]]:
            (t, s), used = chain(r)
            if not used:
                continue
            out.append(dict(r, id=f"{r['id']}~adv", text=t, spans=s, source="adv", orig_source=r["source"], adv_ops=used))
            cnt[(lg, sp, "attack")] += 1
    else:
        n = 0
        for r in rs:
            if n >= CAP_SAFE[sp]:
                break
            c = safe_twin(r)
            if c:
                out.append(dict(r, id=f"{r['id']}~advsafe", text=c[0], spans=[], source="adv", orig_source=r["source"], adv_ops=[c[1]]))
                cnt[(lg, sp, "safe")] += 1; n += 1

assert len({r["id"] for r in out}) == len(out)
with open(ROOT / "data/unified/day10_adv.jsonl", "w", encoding="utf-8") as fp:
    for r in out:
        fp.write(json.dumps(r, ensure_ascii=False) + "\n")
summ = {"|".join(k): v for k, v in sorted(cnt.items())}
json.dump(summ, open(ROOT / "results/day10/adv_build.json", "w"), indent=1)
print(len(out)); print(json.dumps(summ, indent=0))
