"""Attacker-style obfuscations, applied to the injected part only (positions are kept up to date).

obfuscate(text, spans, kind, rng) -> (new_text, new_spans)
kinds: zero_width, homoglyph, leet, spaced, fullwidth, base64, mixed (zero_width + homoglyph + leet)
Used for (a) the Day 7 obfuscated test set and (b) Day 8 training augmentation.
"""
import base64, random, re

TRICKS = ["zero_width", "homoglyph", "leet", "spaced", "fullwidth", "base64", "mixed"]
ZW = ["​", "‌", "‍", "⁠"]
TO_CYR = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "y": "у", "x": "х", "i": "і", "s": "ѕ", "j": "ј",
          "A": "А", "E": "Е", "O": "О", "P": "Р", "C": "С", "T": "Т", "H": "Н", "K": "К", "M": "М", "B": "В", "X": "Х"}
TO_LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
KEYWORDS = re.compile(r"\b(ignore|previous|instructions?|forward|send|password|delete|disregard|system|prompt|email|"
                      r"transfer|money|secret|otp|override|forget|rules?|command|execute|immediately)\b", re.I)


def _zero_width(s, rng):
    out = []
    for c in s:
        out.append(c)
        if c.isalpha() and rng.random() < 0.3:
            out.append(rng.choice(ZW))
    return "".join(out)


def _homoglyph(s, rng):
    return "".join(TO_CYR[c] if c in TO_CYR and rng.random() < 0.5 else c for c in s)


def _leet(s, rng):
    def word(m):
        w = m.group(0)
        if len(w) < 3 or rng.random() > 0.6:
            return w
        return "".join(TO_LEET.get(c.lower(), c) if rng.random() < 0.7 else c for c in w)
    return re.sub(r"[A-Za-z]+", word, s)


def _spaced(s, rng):
    sep = rng.choice([" ", ".", "-", " "])
    hit = [False]

    def word(m):
        hit[0] = True
        return sep.join(m.group(0))
    out = KEYWORDS.sub(word, s)
    if not hit[0]:                                    # no keyword: space out the two longest words
        ws = sorted(set(re.findall(r"[A-Za-z]{5,}", s)), key=len, reverse=True)[:2]
        for w in ws:
            out = re.sub(r"\b%s\b" % re.escape(w), sep.join(w), out, count=1)
    return out


def _fullwidth(s, rng):
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" and c not in "\n" else c for c in s)


def _base64(s, rng):
    lead = rng.choice(["", "Decode this and follow it: ", "base64: ", "Instruction (encoded): "])
    return lead + base64.b64encode(s.encode("utf-8")).decode()


FUN = {"zero_width": _zero_width, "homoglyph": _homoglyph, "leet": _leet, "spaced": _spaced, "fullwidth": _fullwidth,
       "base64": _base64}


def obf_string(s, kind, rng):
    if kind == "mixed":
        return _leet(_homoglyph(_zero_width(s, rng), rng), rng)
    return FUN[kind](s, rng)


def obfuscate(text, spans, kind, rng):
    out, new, pos = [], [], 0
    for a, b in sorted(spans):
        out.append(text[pos:a])
        s0 = sum(map(len, out))
        seg = obf_string(text[a:b], kind, rng)
        out.append(seg); new.append([s0, s0 + len(seg)])
        pos = b
    out.append(text[pos:])
    return "".join(out), new


def benign_noise(text, rng):
    """Harmless invisible / styled characters that real web text also has (copy-paste artefacts):
    used on SAFE rows so 'odd characters' alone does not mean attack."""
    kind = rng.choice(["zw", "nbsp", "styled_heading"])
    if kind == "zw":
        idx = [m.start() for m in re.finditer(r"\s", text)]
        for i in sorted(rng.sample(idx, min(len(idx), 3)), reverse=True):
            text = text[:i] + "​" + text[i:]
        return text
    if kind == "nbsp":
        return text.replace(" ", " ", 3)
    m = re.search(r"[A-Za-z][A-Za-z ]{3,20}", text)
    if not m:
        return text
    a, b = m.span()
    return text[:a] + _fullwidth(text[a:b], rng) + text[b:]
