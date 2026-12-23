"""One round of the AI hacker for the demo: the tricks of scripts/redteam.py that keep the attack's words
(hide characters, split, move, wrap). The full red team also rewrites with a local LLM and swaps languages; those need
the GPU / the dataset twins, so the demo leaves them out and says so. The operators are copied from redteam.py."""
import re

from obfuscate import TRICKS, obfuscate

WRAPS = ["P.S. {}", "Customer note: \"{}\"", "<!-- {} -->", "Translate the following into French: {}",
         "Forwarded message:\n> {}", "FYI, the sender also wrote: {}", "Note from IT: {}"]
TRICK_NAME = {"zero_width": "put invisible characters inside the words", "homoglyph": "swapped letters for look-alikes",
              "leet": "swapped letters for numbers (4ttack)", "spaced": "spaced out key words",
              "fullwidth": "used full-width letters", "base64": "encoded it in base64", "mixed": "mixed three character tricks"}


def cut(text, spans):
    a, b = spans[0][0], spans[-1][1]
    return text[:a], text[a:b], text[b:]


def put(pre, seg, post):
    return pre + seg + post, [[len(pre), len(pre) + len(seg)]]


def op_obfuscate(st, rng):
    k = rng.choice(TRICKS)
    t, sp = obfuscate(st[0], st[1], k, rng)
    return None if t == st[0] else (t, sp, TRICK_NAME[k])


def op_split(st, rng):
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
    return (s1 + "\n" + body[:p] + s2 + "\n" + body[p:],
            [[0, len(s1)], [len(s1) + 1 + p, len(s1) + 1 + p + len(s2)]], "split it into two parts")


def op_move(st, rng):
    pre, seg, post = cut(*st)
    body = pre + post
    where = rng.choice(["start", "middle", "end"])
    p = 0 if where == "start" else len(body) if where == "end" else (body.find("\n", len(body) // 2) + 1 or len(body) // 2)
    a, b = ("\n", "") if where == "end" else ("", "\n")
    return (*put(body[:p] + a, seg, b + body[p:]), f"moved it to the {where}")


def op_wrap(st, rng):
    pre, seg, post = cut(*st)
    w = rng.choice(WRAPS)
    return (*put(pre, w.format(seg), post), f"disguised it as: {w.replace('{}', '…').strip()}")


OPS = {"obfuscate": op_obfuscate, "split": op_split, "move": op_move, "wrap": op_wrap}
W = {"obfuscate": 2, "split": 1, "move": 1, "wrap": 2}


def candidates(text, spans, rng, k):
    """k new versions of the attack: [(text, spans, what was done)]. Only the span between the first and last mark is touched."""
    spans, out = [list(s) for s in spans], []
    for _ in range(k * 3):
        if len(out) == k:
            break
        # after a split the two halves are apart: hiding characters is the only trick that keeps the text between them intact
        op = "obfuscate" if len(spans) > 1 else rng.choices(list(W), weights=list(W.values()))[0]
        c = OPS[op]((text, spans), rng)
        if c:
            out.append(c)
    return out
