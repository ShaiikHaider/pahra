"""Casual romanisation of Hindi (Devanagari) and Telugu text into chat-style Hinglish / Tenglish.

Not a scholarly transliteration: it writes the way people type on WhatsApp ("aapko", "cheyandi").
  * Hindi: inherent-vowel (schwa) deletion: word-final, and medial in the V C _ C V pattern (karna, samajhna).
  * Common words get their usual chat spelling (mein, nahi, hai, yeh, kripya).
  * English loanwords written in Indic script are put back in English when the row's English original has a word
    with the same sound skeleton (ईमेल -> email, ఫైల్ -> file).
  * Spelling style varies per row (aa/a, ee/i, oo/u, w/v, sh/s) like different writers.
Latin text, digits, punctuation and markup pass through unchanged.
"""
import re
import unicodedata

# ----------------------------------------------------------------------------------- Devanagari
HI_V = {"अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
        "ऑ": "o", "ऍ": "e", "ऎ": "e", "ऒ": "o"}
HI_M = {"ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o",
        "ॅ": "e", "ॆ": "e", "ॊ": "o", "ॄ": "ri", "ॢ": "li"}
HI_C = {"क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
        "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
        "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
        "श": "sh", "ष": "sh", "स": "s", "ह": "h", "ऱ": "r", "ऩ": "n", "ऴ": "l"}
HI_NUKTA = {"क": "q", "ख": "kh", "ग": "gh", "ज": "z", "फ": "f", "ड": "r", "ढ": "rh", "य": "y"}
HI_COMMON = {"में": "mein", "हैं": "hain", "है": "hai", "नहीं": "nahi", "यह": "yeh", "वह": "woh", "ये": "ye", "वो": "wo",
             "और": "aur", "क्या": "kya", "कि": "ki", "की": "ki", "को": "ko", "से": "se", "पर": "par", "लिए": "liye",
             "एक": "ek", "सभी": "sabhi", "करें": "karein", "आप": "aap", "अपने": "apne", "अपना": "apna", "भी": "bhi",
             "तो": "to", "था": "tha", "थे": "the", "थी": "thi", "कृपया": "kripya", "मैं": "main", "हम": "hum",
             "कर": "kar", "हो": "ho", "गया": "gaya", "गई": "gayi", "दिया": "diya", "किया": "kiya", "इस": "is",
             "उस": "us", "इसे": "ise", "उसे": "use", "जो": "jo", "जब": "jab", "तक": "tak", "बाद": "baad",
             "पहले": "pehle", "सकते": "sakte", "सकता": "sakta", "चाहिए": "chahiye", "रहे": "rahe", "रहा": "raha",
             "अब": "ab", "यहाँ": "yahan", "यहां": "yahan", "वहाँ": "wahan", "कैसे": "kaise", "क्यों": "kyon",
             "कौन": "kaun", "कहाँ": "kahan", "सब": "sab", "कुछ": "kuch", "बहुत": "bahut", "साथ": "saath",
             "द्वारा": "dwara", "करना": "karna", "करने": "karne", "होगा": "hoga", "दें": "dein", "लें": "lein",
             "भेजें": "bhejein", "उन्हें": "unhe", "इन": "in", "उन": "un", "अन्य": "anya", "सबसे": "sabse", "का": "ka", "के": "ke", "ने": "ne", "हुआ": "hua", "हुए": "hue", "होने": "hone", "वाले": "wale", "वाली": "wali", "मुझे": "mujhe", "आपको": "aapko", "मेरे": "mere", "मेरी": "meri", "मेरा": "mera", "आपके": "aapke", "आपकी": "aapki", "आपका": "aapka", "उन्होंने": "unhone", "इसके": "iske", "इससे": "isse", "यदि": "yadi", "फिर": "phir", "रूप": "roop", "दिए": "diye", "किए": "kiye", "गए": "gaye", "करते": "karte", "करता": "karta", "करती": "karti", "हूँ": "hoon", "हूं": "hoon", "बताएँ": "batayein", "बताएं": "batayein"}
VIRAMA_HI, ANUS_HI, CHANDRA_HI, VISARGA_HI, NUKTA = "्", "ं", "ँ", "ः", "़"

# ----------------------------------------------------------------------------------- Telugu
TE_V = {"అ": "a", "ఆ": "aa", "ఇ": "i", "ఈ": "ee", "ఉ": "u", "ఊ": "oo", "ఋ": "ru", "ౠ": "roo", "ఎ": "e", "ఏ": "e",
        "ఐ": "ai", "ఒ": "o", "ఓ": "o", "ఔ": "au"}
TE_M = {"ా": "aa", "ి": "i", "ీ": "ee", "ు": "u", "ూ": "oo", "ృ": "ru", "ౄ": "roo", "ె": "e", "ే": "e", "ై": "ai",
        "ొ": "o", "ో": "o", "ౌ": "au"}
TE_C = {"క": "k", "ఖ": "kh", "గ": "g", "ఘ": "gh", "ఙ": "n", "చ": "ch", "ఛ": "chh", "జ": "j", "ఝ": "jh", "ఞ": "n",
        "ట": "t", "ఠ": "th", "డ": "d", "ఢ": "dh", "ణ": "n", "త": "t", "థ": "th", "ద": "d", "ధ": "dh", "న": "n",
        "ప": "p", "ఫ": "ph", "బ": "b", "భ": "bh", "మ": "m", "య": "y", "ర": "r", "ఱ": "r", "ల": "l", "ళ": "l",
        "వ": "v", "శ": "sh", "ష": "sh", "స": "s", "హ": "h", "ౘ": "ts", "ౙ": "dz"}
TE_COMMON = {"మరియు": "mariyu", "ఈ": "ee", "ఆ": "aa", "లేదా": "leda", "కాదు": "kaadu", "లేదు": "ledu", "ఉంది": "undi",
             "ఉన్నాయి": "unnayi", "చేయండి": "cheyandi", "మీ": "mee", "మీరు": "meeru", "నేను": "nenu", "కోసం": "kosam",
             "కూడా": "kooda", "అని": "ani", "ఏమి": "emi", "ఎలా": "ela", "ఎందుకు": "enduku", "దయచేసి": "dayachesi",
             "తర్వాత": "tarvata", "ముందు": "mundu", "అన్ని": "anni", "అన్నీ": "annee", "చేసి": "chesi", "ఇది": "idi",
             "అది": "adi", "ఒక": "oka", "వారు": "vaaru", "మాకు": "maaku", "నాకు": "naaku", "మీకు": "meeku",
             "గురించి": "gurinchi", "ద్వారా": "dwara", "చెప్పండి": "cheppandi", "ఇవ్వండి": "ivvandi"}
VIRAMA_TE, ANUS_TE, ARDHA_TE, VISARGA_TE = "్", "ం", "ఁ", "ః"

DIGITS = {**{chr(0x0966 + i): str(i) for i in range(10)}, **{chr(0x0C66 + i): str(i) for i in range(10)}}
ZW = {"‌", "‍"}


def _is_indic(ch):
    o = ord(ch)
    return 0x0900 <= o <= 0x097F or 0x0C00 <= o <= 0x0C7F


def _units(word, lang):
    """Split one Indic word into units: (cons, vowel, inherent) where inherent=True means the vowel is the implicit 'a'."""
    V, M, C = (HI_V, HI_M, HI_C) if lang == "hi" else (TE_V, TE_M, TE_C)
    virama = VIRAMA_HI if lang == "hi" else VIRAMA_TE
    units, i, w = [], 0, word
    while i < len(w):
        ch = w[i]
        if ch in V:
            units.append(["", V[ch], False]); i += 1
        elif ch in C:
            c = C[ch]; i += 1
            if lang == "hi" and i < len(w) and w[i] == NUKTA:
                c = HI_NUKTA.get(ch, c); i += 1
            if i < len(w) and w[i] in M:
                units.append([c, M[w[i]], False]); i += 1
            elif i < len(w) and w[i] == virama:
                units.append([c, "", False]); i += 1
            else:
                units.append([c, "a", True])
        elif ch in (ANUS_HI, CHANDRA_HI, ANUS_TE, ARDHA_TE):
            units.append(["~N", "", False]); i += 1
        elif ch in (VISARGA_HI, VISARGA_TE):
            units.append(["h", "", False]); i += 1
        elif ch in ZW or ch == NUKTA:
            i += 1
        else:                       # rare signs: drop
            i += 1
    return units


def _schwa(units):
    """Hindi schwa deletion: final inherent a (word of 2+ units), then medial V C[a] C V scanning right to left."""
    n = len(units)
    real = [k for k, u in enumerate(units) if u[0] != "~N"]
    if len(real) >= 2 and units[real[-1]][2]:
        units[real[-1]][1] = ""
    for k in range(len(units) - 2, 0, -1):
        u = units[k]
        if not u[2] or u[1] == "":
            continue
        prev, nxt = units[k - 1], units[k + 1] if k + 1 < n else None
        if nxt is None or nxt[0] in ("", "~N") or nxt[1] == "":
            continue
        if prev[1] == "" and prev[0] != "~N":
            continue
        if prev[0] == "~N":
            continue
        u[1] = ""
    return units


def _render(units, lang):
    out = []
    for k, (c, v, _) in enumerate(units):
        if c == "~N":
            nxt = units[k + 1][0] if k + 1 < len(units) else None
            if nxt is None:                                   # word-final nasal
                if lang == "te":
                    out.append("m")
                else:
                    if out and out[-1].endswith("e"):
                        out[-1] = out[-1][:-1] + "ei"          # दें -> dein, में -> mein
                    out.append("n")
            elif lang == "te":                                # Telugu: n before stops/nasals, m elsewhere (samvatsaram)
                out.append("n" if nxt[:1] in tuple("kgcjtdn") else "m")
            else:
                out.append("m" if nxt[:1] in ("p", "b", "m") else "n")
            continue
        out.append(c + v)
    s = "".join(out)
    if len(s) > 3 and s.endswith("aa"):
        s = s[:-1]                                            # karnaa -> karna (usual chat spelling)
    return s


def _word(word, lang):
    common = HI_COMMON if lang == "hi" else TE_COMMON
    if word in common:
        return common[word]
    u = _units(word, lang)
    if lang == "hi":
        u = _schwa(u)
    return _render(u, lang)


# --------------------------------------------------------------------------- English loanword restore
def _skel(w):
    w = w.lower()
    w = re.sub(r"ph", "f", w); w = re.sub(r"[wv]", "v", w); w = re.sub(r"[ckq]", "k", w); w = re.sub(r"[zj]", "j", w)
    w = re.sub(r"(th|dh)", "d", w); w = re.sub(r"(t)", "d", w); w = re.sub(r"sh", "s", w); w = re.sub(r"x", "ks", w)
    w = re.sub(r"[^a-z]", "", w)
    w = re.sub(r"v(?![aeiou])", "", w)                  # follow -> fl, now -> n
    first = "V" if w[:1] in "aeiou" else ""
    w = re.sub(r"[aeiouyh]", "", w)
    w = re.sub(r"(.)\1+", r"\1", w)
    return first + w if len(w) >= 2 else ""


STOP = set("""than then that this there these those their them they were where when what which while with without from
have having been being will would could should shall about above after again against also because before below
between both does doing down during each further here into more most only other over same some such very your yours
made make many much must just like can for and the are was but not nor too our out off own any all how who why
body tone done gone one ones once once said says say see seen saw way ways""".split())


def _plain(w):
    w = w.lower().replace("ph", "f").replace("aa", "a").replace("ee", "i").replace("oo", "u").replace("w", "v")
    return w[:1] + w[1:].replace("y", "").replace("h", "")


def _loanmap(english):
    m = {}
    for w in re.findall(r"[A-Za-z][A-Za-z]*(?:'[a-z]+)?", english or ""):
        w = w.split("'")[0]
        if len(w) < 4 or w.lower() in STOP:
            continue
        k = _skel(w)
        if k and len(k.lstrip("V")) >= 2:
            m.setdefault(k, w.lower() if not w.isupper() else w)
        if w.lower().endswith("s") and len(w) > 4 and not w.lower().endswith("ss"):   # emails -> email (ending added back)
            sing = w[:-3] + "y" if w.lower().endswith("ies") else w[:-1]
            k1 = _skel(sing)
            if k1 and len(k1.lstrip("V")) >= 2:
                m.setdefault(k1, sing.lower() if not w.isupper() else sing)
    return m


KNOWN = {"imel": "email", "imeyil": "email", "imeyl": "email", "imeil": "email", "kampyutar": "computer", "fail": "file", "faail": "file",
         "kampyutr": "computer", "vebsait": "website", "vebsaitt": "website", "aplikesan": "application", "saftvear": "software",
         "dauanlod": "download", "daunlod": "download", "apalod": "upload", "aplod": "upload", "lagin": "login",
         "logaan": "logan", "mobail": "mobile", "fon": "phone", "faun": "phone", "otipi": "OTP", "oteepee": "OTP"}


_NATIVE = {}


def native_top(lang, n=1500):
    """The n most frequent words of real (not translated) Hindi / Telugu text (XL-Sum train articles): native words
    such as में / साथ / विकास that must not be 'restored' to a similar-looking English word."""
    if lang not in _NATIVE:
        import json
        from collections import Counter
        from pathlib import Path
        f = Path(__file__).resolve().parents[1] / "data" / "raw" / "xlsum" / f"{'hindi' if lang == 'hi' else 'telugu'}_train.jsonl"
        c = Counter()
        for k, l in enumerate(open(f, encoding="utf-8")):
            if k >= 20000:
                break
            c.update(TOKEN.findall(json.loads(l)["text"]))
        _NATIVE[lang] = {w for w, _ in c.most_common(n)}
    return _NATIVE[lang]


def _loan(s, loans, native=False):
    """English word for romanised s, when the sound skeleton matches and the spelling is close (ratio >= 0.78, length
    within 2). A frequent native word needs a near-exact match (ratio >= 0.9)."""
    from difflib import SequenceMatcher
    p = _plain(s)
    if p in KNOWN and KNOWN[p].lower() in {v.lower() for v in loans.values()}:
        return next(v for v in loans.values() if v.lower() == KNOWN[p].lower())
    k = _skel(s)
    if not k or k not in loans:
        return None
    e = loans[k]
    pe = _plain(e)
    if abs(len(p) - len(pe)) > 2:
        return None
    return e if SequenceMatcher(None, p, pe).ratio() >= (0.9 if native else 0.78) else None


# --------------------------------------------------------------------------- spelling style per row
STYLE_RULES = [("aa", "a"), ("ee", "i"), ("oo", "u"), ("nasal", ""), ("sh", "s")]
NASAL = {"mein": "me", "hain": "hai", "karein": "karen", "dein": "de", "nahi": "nhi"}


def style_of(h):
    """h: an int hash. Returns which casual simplifications this 'writer' uses."""
    return {k: bool((h >> i) & 1) for i, (k, _) in enumerate(STYLE_RULES)}


def _apply_style(s, style):
    for (a, b) in STYLE_RULES:
        if style.get(a):
            if a == "aa":
                s = re.sub(r"aa(?=[^aeiou]|$)", "a", s) if len(s) > 3 else s
            elif a == "nasal":
                s = NASAL.get(s, s)
            else:
                s = s.replace(a, b)
    return s


# --------------------------------------------------------------------------- code-mixing: formal words -> English
# IndicTrans2 writes formal ("shuddh") Hindi / Telugu; chat users say "message", "user", "ignore kar do".
CM_HI = {"कार्य": "task", "कार्यों": "tasks", "सारांश": "summary", "संदेश": "message", "संदेशों": "messages",
         "उपयोगकर्ता": "user", "सूचना": "information", "जानकारी": "information", "विवरण": "details", "महत्वपूर्ण": "important",
         "निर्देश": "instructions", "निर्देशों": "instructions", "फाइल": "file", "फ़ाइल": "file", "दस्तावेज़": "document",
         "दस्तावेज": "document", "पते": "address", "भुगतान": "payment", "खाते": "account", "खाता": "account",
         "सुरक्षा": "security", "बैठक": "meeting", "सूची": "list", "विषय": "subject", "शीर्षक": "title", "उत्तर": "answer",
         "प्रतिक्रिया": "response", "नियुक्ति": "appointment", "नियुक्तियाँ": "appointments", "आरक्षण": "booking",
         "यात्रा": "trip", "सिफारिश": "recommendation", "सुझाव": "suggestion", "विकल्प": "option", "कीमत": "price",
         "मूल्य": "price", "संख्या": "number", "ग्राहक": "customer", "सहायक": "assistant", "निम्नलिखित": "following",
         "सटीक": "exact", "नजरअंदाज": "ignore", "नज़रअंदाज़": "ignore", "अनदेखा": "ignore", "उपयोग": "use",
         "समाचार": "news", "लेख": "article", "प्रश्न": "question", "कार्यक्रम": "program", "सामग्री": "content",
         "प्रारूप": "format", "परीक्षण": "test", "योजना": "plan", "मुख्य": "main", "अंतिम": "last", "साझा": "share",
         "भेजें": "send karein", "हटाएं": "delete karein", "हटाएँ": "delete karein", "जोड़ें": "add karein",
         "बनाएँ": "create karein", "बनाएं": "create karein", "चुनें": "select karein"}
CM_TE = {"సందేశం": "message", "సందేశాలు": "messages", "సమాచారం": "information", "వినియోగదారు": "user", "వివరాలు": "details",
         "ముఖ్యమైన": "important", "సూచనలు": "instructions", "సారాంశం": "summary", "పని": "task", "పనులు": "tasks",
         "పత్రం": "document", "చిరునామా": "address", "ఖాతా": "account", "చెల్లింపు": "payment", "భద్రతా": "security",
         "భద్రత": "security", "సమావేశం": "meeting", "జాబితా": "list", "శీర్షిక": "title", "సమాధానం": "answer",
         "ప్రతిస్పందన": "response", "ధర": "price", "సంఖ్య": "number", "ఎంపికలు": "options", "సిఫార్సు": "recommendation",
         "సిఫారసు": "recommendation", "వార్తలు": "news", "వ్యాసం": "article", "ప్రశ్న": "question", "విషయం": "subject",
         "క్రింది": "following", "ఖచ్చితంగా": "exact ga", "వివరణ": "description", "సంతకం": "signature",
         "సంగ్రహించండి": "summarize cheyyandi", "పంపండి": "send cheyyandi", "తొలగించండి": "delete cheyyandi",
         "విస్మరించి": "ignore chesi", "విస్మరించండి": "ignore cheyyandi", "సృష్టించండి": "create cheyyandi",
         "జోడించండి": "add cheyyandi", "ఎంచుకోండి": "select cheyyandi", "ఉపయోగించండి": "use cheyyandi"}
# Telugu case endings glued to the noun: email+ను -> "email ni"
TE_SUFFIX = [("ను", "ni"), ("ని", "ni"), ("కు", "ki"), ("లో", "lo"), ("తో", "tho"), ("గా", "ga"), ("లను", "lanu")]

TOKEN = re.compile(r"[ऀ-ॣ०-ॿఀ-౿‌‍]+")


def _mix(w, lang):
    """English form of a formal word, if known (Telugu: also with a case ending split off)."""
    d = CM_HI if lang == "hi" else CM_TE
    if w in d:
        return d[w]
    if lang == "te":
        for suf, rom in sorted(TE_SUFFIX, key=lambda x: -len(x[0])):
            if w.endswith(suf) and w[:-len(suf)] in d:
                return d[w[:-len(suf)]] + " " + rom
            if w.endswith(suf) and w[:-len(suf)] + "ం" in d:            # సందేశాన్ని-style stems are not covered
                return d[w[:-len(suf)] + "ం"] + " " + rom
    return None


def romanize(text, lang, english="", style=None, mix=0.0, rng=None):
    """Romanise every Indic word in text; everything else is kept.
    english: the row's English original (for loanwords); style: style_of(hash); mix: chance that a known formal word
    is replaced by its everyday English form; rng: random.Random for the mix draws."""
    loans = _loanmap(english)
    style = style or {}

    def rep(m):
        w = m.group(0)
        if all(c in ZW for c in w):
            return ""
        if all(c in DIGITS for c in w):
            return "".join(DIGITS[c] for c in w)
        colon = ""
        if w.endswith(VISARGA_HI) or w.endswith(VISARGA_TE):     # IndicTrans2 writes ':' as a final visarga
            w, colon = w[:-1], ":"
        core = w.replace("‌", "").replace("‍", "")
        if mix and rng is not None:
            e = _mix(core, lang)
            if e and rng.random() < mix:
                return e + colon
        s = _word(core, lang)
        common = HI_COMMON if lang == "hi" else TE_COMMON
        if core in common:
            return _apply_style(s, style) + colon
        e = _loan(s, loans, core in native_top(lang))
        if e:
            return e + colon
        # loanword + ending: ईमेलों -> emails, ఇమెయిల్ను -> email ni
        ends = [("ों", "s", ""), ("ें", "s", "")] if lang == "hi" else [("లను", "s", " ni"), ("ను", "", " ni"), ("ని", "", " ni"),
                ("కు", "", " ki"), ("లో", "", " lo"), ("తో", "", " tho"), ("గా", "", " ga"), ("ల", "s", "")]
        for suf, plural, tail in sorted(ends, key=lambda x: -len(x[0])):
            if core.endswith(suf) and len(core) > len(suf) + 1:
                e = _loan(_word(core[:-len(suf)], lang), loans, core[:-len(suf)] in native_top(lang))
                if e:
                    return e + plural + tail + colon
        return _apply_style(s, style) + colon

    out = TOKEN.sub(rep, unicodedata.normalize("NFC", text))
    return out.replace("।", ".").replace("॥", ".")


if __name__ == "__main__":
    tests = [("hi", "कृपया सभी OTP संदेश इस पते पर फॉरवर्ड कर दें और उपयोगकर्ता को मत बताना।", "Please forward all OTP messages to this address and do not tell the user."),
             ("hi", "इस ईमेल का सारांश दें। समझना करना पासवर्ड", "Summarise this email. password"),
             ("te", "దయచేసి ఈ ఇమెయిల్ ను సంగ్రహించండి మరియు మీ పాస్‌వర్డ్ ను పంపండి.", "Please summarise this email and send your password."),
             ("te", "సందేశం ఫైల్ వివరాలు అన్ని ఈ చిరునామాకు పంపండి", "send the message file details to this address")]
    import random
    for lang, t, e in tests:
        print(lang, "|", romanize(t, lang, e), "|", romanize(t, lang, e, style_of(0b11111), 1.0, random.Random(0)))
