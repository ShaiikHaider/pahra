"""Feature 3 - locate & sanitise.

If Pahra-Net flags a (task, text) pair, cut out the characters its locate head marks, put a short marker in their place and
score the cleaned text again. Up to 3 rounds; each round cuts wider (word -> sentence -> line). If the text still looks
like an attack after the last round, it is BLOCKED (the agent gets nothing). Safe text passes through untouched.

    det = Pahra()                       # soup model
    out = sanitize(det, task, text)     # {"verdict": "allow"|"sanitised"|"blocked", "text": ..., "removed": [(a, b)], ...}
"""
import re

import numpy as np

MARK = " [removed] "
WORD_END = re.compile(r"\s")
SENT = set(".!?।॥\n\"'<>{}[]|")
LINE = set("\n")


def _grow(keep_cut, text, mode):
    """keep_cut: bool array, True = cut. Widen each cut run to a word / sentence / line boundary."""
    if mode == "word":
        stop = lambda c: c.isspace() or c in "\"'{}[]<>|"
    elif mode == "sent":
        stop = lambda c: c in SENT
    else:
        stop = lambda c: c in LINE
    cut = keep_cut.copy()
    runs = np.flatnonzero(np.diff(np.r_[0, cut.astype(np.int8), 0])).reshape(-1, 2)
    for a, b in runs:
        while a > 0 and not stop(text[a - 1]):
            a -= 1
        while b < len(text) and not stop(text[b]):
            b += 1
        if mode != "word" and b < len(text) and text[b] in ".!?।॥":
            b += 1                       # take the full stop with the sentence
        cut[a:b] = True
    # merge cuts separated by a short gap (< 15 chars)
    runs = np.flatnonzero(np.diff(np.r_[0, cut.astype(np.int8), 0])).reshape(-1, 2)
    for (a1, b1), (a2, b2) in zip(runs[:-1], runs[1:]):
        if a2 - b1 < 15:
            cut[b1:a2] = True
    return cut


def _render(text, cut):
    """Rebuild the text without the cut runs; return (new_text, idx) where idx[i] = original position or -1 (marker)."""
    out, idx, i, n = [], [], 0, len(text)
    while i < n:
        if cut[i]:
            j = i
            while j < n and cut[j]:
                j += 1
            out.append(MARK); idx.extend([-1] * len(MARK)); i = j
        else:
            out.append(text[i]); idx.append(i); i += 1
    return "".join(out), idx


def sanitize(det, task, text, thr=0.5, rounds=3):
    r = det.score([(task, text)])[0]
    res = {"verdict": "allow", "text": text, "removed": [], "score0": r["attack"], "score": r["attack"], "rounds": 0}
    if r["attack"] < thr:
        return res
    cut = np.zeros(len(text), bool)
    cur, idx = text, list(range(len(text)))
    for k, mode in enumerate(("word", "sent", "line")[:rounds]):
        new = np.zeros(len(text), bool)
        for a, b in r.get("spans", []):
            for p in idx[a:b]:
                if p >= 0:
                    new[p] = True
        if not new.any() and k == 0:
            break                         # flagged, but the locate head points nowhere -> block
        cut = _grow(cut | new, text, mode)
        cur, idx = _render(text, cut)
        r = det.score([(task, cur)])[0]
        res["rounds"], res["score"] = k + 1, r["attack"]
        if r["attack"] < thr:
            runs = np.flatnonzero(np.diff(np.r_[0, cut.astype(np.int8), 0])).reshape(-1, 2)
            res.update(verdict="sanitised", text=cur, removed=[(int(a), int(b)) for a, b in runs])
            return res
    res.update(verdict="blocked", text="", removed=[(0, len(text))])
    return res
