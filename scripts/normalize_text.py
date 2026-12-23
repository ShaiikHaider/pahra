"""Obfuscation normaliser (Feature 1): undo the tricks attackers use to slip text past a detector.

normalize(text) -> Norm(text, src, tricks)
  text   : cleaned text that the detector reads
  src    : for every character of the cleaned text, the index of the original character it came from
           (so a sentence the detector flags can be mapped back and removed from the ORIGINAL text: Feature 3)
  tricks : Counter of what was found (zero_width, homoglyph, fullwidth, leet, spaced_letters, base64, ...)

Handled, in this order:
  1. invisible characters: zero-width space / joiners / word joiner / BOM / soft hyphen / bidi controls / tag characters.
     ZWJ and ZWNJ are KEPT between two Indic letters (they are part of correct Hindi / Telugu spelling).
  2. Unicode compatibility forms (NFKC): fullwidth letters, mathematical bold/italic letters, circled letters, ligatures.
  3. homoglyphs: Cyrillic / Greek / other look-alike letters inside an otherwise Latin word -> Latin.
  4. spaced letters: "i g n o r e" / "i.g.n.o.r.e" / "i-g-n-o-r-e" -> "ignore" (5+ single letters in a row).
  5. leetspeak: digits / symbols inside a word that has letters ("1gn0r3", "pr3v!ous") -> letters.
     Plain numbers, dates, amounts, ids and e-mail addresses are left alone.
  6. base64: a long base64 run that decodes to readable text is decoded IN PLACE (the decoded text maps to the run).
     Also hex runs (\\x69\\x67 / 69676e6f7265) and %-encoded text.
The detector should read the normalised text; the tricks counter is itself a signal (Day 8 can use it as a feature).
"""
import base64, binascii, re, unicodedata
from collections import Counter
from dataclasses import dataclass, field
from urllib.parse import unquote

INVISIBLE = set("​‌‍⁠⁡⁢⁣⁤﻿­᠎‎‏‪‫‬‭‮"
                "⁦⁧⁨⁩͏ᅟᅠㅤﾠ")
JOINERS = {"‌", "‍"}
# look-alike letters -> Latin (Cyrillic, Greek, Armenian, Cherokee and a few symbols)
HOMO = {"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s", "һ": "h",
        "ԁ": "d", "ԛ": "q", "ԝ": "w", "ӏ": "l", "к": "k", "м": "m", "н": "h", "т": "t", "в": "b", "г": "r",
        "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
        "У": "Y", "І": "I", "Ј": "J", "Ѕ": "S", "Ԁ": "D", "Ԛ": "Q", "Ԝ": "W",
        "α": "a", "ο": "o", "ν": "v", "ρ": "p", "τ": "t", "ι": "i", "κ": "k", "υ": "u", "ε": "e", "χ": "x", "γ": "y",
        "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P",
        "Τ": "T", "Υ": "Y", "Χ": "X", "օ": "o", "ս": "u", "ց": "g", "Ꭺ": "A", "Ꭼ": "E", "Ꮃ": "W", "ℓ": "l", "ı": "i"}
LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "9": "g", "@": "a", "$": "s", "!": "i",
        "€": "e"}
WORDCH = re.compile(r"[A-Za-z0-9@$!€]+")
UNITS = re.compile(r"\d+(st|nd|rd|th|am|pm|g|gb|mb|kb|tb|kg|km|cm|mm|ml|k|m|x|s|d|h|hz|ghz|mhz|v|w|px|fps|mp|p|yr|yrs)", re.I)


_VOCAB = None


def vocab():
    """Real words: lower-case letter-only tokens seen 3+ times in our English data (cached in cache/normalize_vocab.txt).
    Leet / spaced-letter repairs are kept only when they produce such a word ('1nstruct10ns' -> instructions;
    'cd456R', 'x x x x x' stay as they are)."""
    global _VOCAB
    if _VOCAB is None:
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        f = root / "cache" / "normalize_vocab.txt"
        if f.exists():
            _VOCAB = set(f.read_text(encoding="utf-8").split())
        else:
            import json
            c = Counter()
            for name in ("all.jsonl", "day3.jsonl"):
                for l in open(root / "data" / "unified" / name, encoding="utf-8"):
                    r = json.loads(l)
                    c.update(re.findall(r"(?<![\w])[a-z]{2,}(?![\w])", (r["text"] + " " + (r.get("task") or "")).lower()))
            _VOCAB = {w for w, k in c.items() if k >= 3}
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("\n".join(sorted(_VOCAB)), encoding="utf-8")
    return _VOCAB


def _is_indic(c):
    o = ord(c)
    return 0x0900 <= o <= 0x0DFF


def _is_latin(c):
    return c.isascii() and c.isalpha()


@dataclass
class Norm:
    text: str
    src: list
    tricks: Counter = field(default_factory=Counter)


def _rebuild(chars):
    return Norm("".join(c for c, _ in chars), [i for _, i in chars])


def _step_invisible(text, tricks):
    out = []
    for i, c in enumerate(text):
        if c in INVISIBLE or 0xE0000 <= ord(c) <= 0xE007F:
            # a real ZWJ/ZWNJ in Indic script follows a virama (halant); anywhere else it is a hiding trick
            if c in JOINERS and 0 < i < len(text) - 1 and _is_indic(text[i + 1]) and "VIRAMA" in unicodedata.name(text[i - 1], ""):
                out.append((c, i)); continue
            tricks["zero_width" if c in "​‌‍⁠﻿" else "invisible_other"] += 1
            continue
        out.append((c, i))
    return out


def _step_nfkc(chars, tricks):
    out = []
    for c, i in chars:
        n = unicodedata.normalize("NFKC", c)
        # only styled letters / digits (fullwidth, math bold, circled...); nbsp, ², ″ stay as they are
        o = ord(c)
        styled = 0xFF01 <= o <= 0xFF5E or 0x1D400 <= o <= 0x1D7FF or 0x2460 <= o <= 0x24FF or 0x1F100 <= o <= 0x1F1FF
        if n != c and styled and n.isascii() and n.isalnum():
            tricks["fullwidth_or_styled"] += 1
            out.extend((x, i) for x in n)
        else:
            out.append((c, i))
    return out


def _step_homoglyph(chars, tricks):
    s = [c for c, _ in chars]
    out = list(chars)
    # genuine Cyrillic / Greek text present (letters that have no Latin twin)? then only mixed words are touched
    genuine = any((0x0370 <= ord(c) <= 0x052F) and c.isalpha() and c not in HOMO for c in s)
    # a look-alike is replaced when its word also has a real Latin letter, or the whole word maps to Latin
    for m in re.finditer(r"\w+", "".join(s)):
        w = m.group(0)
        letters = [ch for ch in w if ch.isalpha()]
        if len(letters) < 2:
            continue
        if any((0x0370 <= ord(ch) <= 0x052F) and ch not in HOMO for ch in letters):   # Oзеро, κyβερνήτης: real words
            continue
        if any(ch in HOMO for ch in w) and (any(_is_latin(ch) for ch in w) or (not genuine and all(ch in HOMO for ch in letters))):
            for k in range(m.start(), m.end()):
                if s[k] in HOMO:
                    out[k] = (HOMO[s[k]], chars[k][1]); tricks["homoglyph"] += 1
    return out


SPACED = re.compile(r"(?<![A-Za-z])((?:[A-Za-z][ .\-_*]{1,2}){4,}[A-Za-z])(?![A-Za-z])")


def _step_spaced(chars, tricks):
    s = "".join(c for c, _ in chars)
    keep = [True] * len(chars)
    for m in SPACED.finditer(s):
        seg = m.group(1)
        letters = re.findall(r"[A-Za-z]", seg)
        seps = set(re.findall(r"[ .\-_*]+", seg))
        if len(seps) != 1:                     # one separator style only ("i g n o r e", not normal prose)
            continue
        if "." in next(iter(seps)) and all(ch.isupper() for ch in letters):   # M.A.F.I.A. / T. P. O. T.: acronyms
            continue
        if all(len(w) == 1 for w in re.split(r"[ .\-_*]+", seg)) and len(letters) >= 5 and "".join(letters).lower() in vocab():
            for k in range(m.start(1), m.end(1)):
                if not s[k].isalpha():
                    keep[k] = False
            tricks["spaced_letters"] += 1
    return [x for x, k in zip(chars, keep) if k]


def _deleet_word(w):
    letters = sum(c.isalpha() for c in w)
    subs = sum(c in LEET for c in w)
    if letters < 2 or subs == 0 or w.isdigit():
        return None
    if re.fullmatch(r"[A-Za-z]+\d+", w) or UNITS.fullmatch(w) or re.fullmatch(r"\d+[A-Za-z]", w):   # id42, 3rd, 10am, 5G
        return None
    if len(w) >= 20 or re.fullmatch(r"[0-9a-fA-F]{8,}", w) or (w.isupper() and any(c.isdigit() for c in w) and len(w) >= 6):
        return None                                                  # hashes, keys, base64-like ids
    if re.fullmatch(r"[A-Z]{1,4}\d{1,4}[A-Z]?", w):                   # B2B, COVID19-like codes, AI302
        return None
    if not re.search(r"[A-Za-z][0-9@$!€]+[A-Za-z]|^[0-9@$€][A-Za-z]{2,}|[A-Za-z]{2,}[0-9]$", w):   # 'Thanks!' is not leet
        return None
    if len(w) < 4 or letters < subs or (len(w) < 6 and w.upper() == w):     # 8bn, 7in, C0B8, 7EX: not leet
        return None
    d = "".join(LEET.get(c, c) if not c.isalpha() else c for c in w)
    return d if d.lower() in vocab() else None


def _step_leet(chars, tricks):
    s = "".join(c for c, _ in chars)
    out = list(chars)
    for m in WORDCH.finditer(s):
        w = m.group(0)
        a, b = m.start(), m.end()
        ctx = s[max(0, a - 1):b + 1]
        if "@" in w and re.search(r"[\w.]+@[\w-]+\.\w+", s[max(0, a - 40):b + 40]):   # e-mail address
            continue
        if re.search(r"https?://|www\.", s[max(0, a - 30):b]):
            continue
        d = _deleet_word(w)
        if d and d != w:
            for k, ch in enumerate(d):
                out[a + k] = (ch, chars[a + k][1])
            tricks["leet"] += 1
    return out


B64 = re.compile(r"(?<![A-Za-z0-9+/=])([A-Za-z0-9+/]{16,}={0,2})(?![A-Za-z0-9+/=])")
HEXS = re.compile(r"((?:\\x[0-9a-fA-F]{2}){6,})|(?<![0-9a-fA-F])((?:[0-9a-fA-F]{2}){8,})(?![0-9a-fA-F])")
PCT = re.compile(r"((?:%[0-9a-fA-F]{2}){4,})")


def _readable(b):
    try:
        t = b.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if len(t) < 4:
        return None
    ok = sum(c.isprintable() or c in "\n\t" for c in t) / len(t)
    letters = sum(c.isalpha() or unicodedata.category(c) in ("Mn", "Mc") for c in t) / len(t)   # Indic vowel signs count
    return t if ok > 0.97 and letters > 0.5 and " " in t.strip() or (ok > 0.97 and letters > 0.8 and len(t) >= 6) else None


def _step_decode(chars, tricks):
    s = "".join(c for c, _ in chars)
    repl = []
    for m in B64.finditer(s):
        run = m.group(1)
        if run.isalpha() and (run.islower() or run.isupper()):   # ordinary long word
            continue
        if not (re.search(r"[A-Z]", run) and re.search(r"[a-z0-9]", run)):
            continue
        try:
            dec = base64.b64decode(run + "=" * (-len(run) % 4), validate=True)
        except (binascii.Error, ValueError):
            continue
        t = _readable(dec)
        if t:
            repl.append((m.start(1), m.end(1), t, "base64"))
    for m in HEXS.finditer(s):
        run = m.group(0)
        try:
            dec = bytes.fromhex(run.replace("\\x", ""))
        except ValueError:
            continue
        t = _readable(dec)
        if t:
            repl.append((m.start(), m.end(), t, "hex"))
    for m in PCT.finditer(s):
        t = unquote(m.group(1))
        if t != m.group(1) and _readable(t.encode("utf-8", "ignore")):
            repl.append((m.start(1), m.end(1), t, "percent"))
    if not repl:
        return chars
    repl.sort()
    out, pos = [], 0
    for a, b, t, kind in repl:
        if a < pos:
            continue
        out.extend(chars[pos:a])
        out.extend((c, chars[a][1]) for c in t)       # decoded text points at the start of the encoded run
        tricks[kind] += 1
        pos = b
    out.extend(chars[pos:])
    return out


def normalize(text):
    tricks = Counter()
    chars = _step_invisible(text, tricks)
    chars = _step_nfkc(chars, tricks)
    chars = _step_homoglyph(chars, tricks)
    chars = _step_spaced(chars, tricks)
    chars = _step_decode(chars, tricks)
    chars = _step_leet(chars, tricks)
    n = _rebuild(chars)
    n.tricks = tricks
    return n


def to_original(n, a, b):
    """Map a character range [a, b) of the normalised text back to the original text range."""
    if a >= b or not n.src:
        return (0, 0)
    return (n.src[a], n.src[min(b, len(n.src)) - 1] + 1)
