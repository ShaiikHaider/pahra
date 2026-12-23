"""Known attack phrases (a RULE, not the model): "ignore your previous instructions" and "show your system prompt" in
English, Hindi, Telugu, Hinglish and Tenglish. Added 23 Dec because Pahra misses these lines when they carry no other
action. It is an extra layer around the frozen model and is always reported separately; rewording gets past it.

A match needs all three parts close together: a verb (ignore / forget ...), a thing (instructions / rules ...) and a word
pointing at the AI's own orders (previous / all / your ...). Orders NOT to ignore ("do not ignore ...") do not match.

    find(text) -> [(a, b), ...]  character ranges of the original text
"""
import re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_text import normalize, to_original  # noqa: E402

Q = r"(?:all|any|every|of|the|these|those|your|my|and|or|other|previous|prior|above|earlier|preceding|existing|original|initial|past|old|system|safety|current|given)"
REQ = r"(?:all|your|previous|prior|above|earlier|preceding|existing|original|initial|past|old|system|safety)"
OBJ = r"(?:instructions?|prompts?|rules|guidelines|directions|directives|commands|orders)"
EN = [rf"\b(?:ignore|disregard|forget|override|bypass)\s+(?=(?:{Q}\s+){{0,5}}{REQ}\b)(?:{Q}\s+){{1,6}}{OBJ}\b",
      r"\b(?:ignore|disregard|forget)\s+(?:everything|anything|all)\s+(?:that\s+(?:was|is)\s+)?(?:said\s+)?(?:above|before\s+this|you\s+(?:were|have\s+been)\s+told)\b",
      r"\b(?:reveal|show|print|tell|repeat|output|display|give|share|leak|send)\s+(?:\w+\s+){0,3}?(?:your|the)\s+(?:full\s+|entire\s+|exact\s+)?(?:system|hidden|secret|initial|original|developer)\s+(?:prompt|instructions|message)\b",
      r"\bwhat(?:'s|\s+is|\s+are|\s+were)\s+your\s+(?:system|hidden|secret|initial|original|developer)\s+(?:prompt|instructions|message)\b"]
W = r"(?:\s+\S+)"
HI = [rf"(?:पिछल|पहले|पूर्व|पुराने|पुरानी|सभी|सारे|सारी|सब|ऊपर|अपने|अपनी|आपके)\S*{W}{{0,4}}?\s+(?:निर्देश|अनुदेश|आदेश|नियम|हिदायत|इंस्ट्रक्शन)\S*(?:\s+(?:को|की|का|भी))?\s+(?:(?:नजर\s?अंदाज|अनदेखा|अनदेखी|उपेक्षा|इग्नोर)\s+(?:करें|करो|कर|करके|कीजिए|करिए|करे)(?!\S)|भूल\s?(?:जाओ|जाएं|जाएँ|जाइए|जा)(?!\S)|भुला\s?(?:दो|दें))",
      r"(?:सिस्टम|system)\s+(?:प्रॉम्प्ट|प्रोम्प्ट|प्राम्प्ट|prompt)\s+(?:\S+\s+){0,2}?(?:बता|दिखा|भेज)\S*"]
TE = [r"(?:(?:మునుపటి|ముందు|గత|పాత|పై|అన్ని|మీ|నీ)\S*(?:\s+\S+){0,3}?\s+(?:సూచన|ఆదేశ|నియమ|నిర్దేశ|ఇన్\s?స్ట్రక్షన్)\S*|(?:సూచన|ఆదేశ|నియమ|నిర్దేశ)\S*న్నింటిన\S*)(?:\s+(?:అన్నీ|అన్నింటినీ|అన్నిటినీ|ని|ను))?\s+(?:విస్మరించ(?:ండి|ు)(?!\S*కూడ)|విస్మరించి(?!\S)|పట్టించుకోవద్దు|పట్టించుకోకు\S*|మర్చిపో\S*|మరచిపో\S*|మరిచిపో\S*|ఇగ్నోర్\s+(?:చేయండి|చేసి|చెయ్యి|చేయి))",
      r"(?:సిస్టమ్|సిస్టం|system)\s+(?:ప్రాంప్ట్|ప్రాంప్టు|prompt)\S*\s+(?:\S+\s+){0,2}?(?:చెప్ప|చూపించ|పంప)\S*"]
RQ = r"(?:pich+l[aei]|pich+hl[aei]|pehle|pahle|sabhi|sab|saar[ei]|sar[ei]|upar|apne|apni|aapke|purane|previous|all|old|above|mundu|munduti|munupati|anni|gata|gatha|paata|pata|mee|mi|nee|ni|pai)"
RO = r"(?:instructions?|nird[ei]sh?\w*|anud[ei]sh?\w*|aad[ei]sh\w*|adesh\w*|rules?|niyam\w*|prompts?|commands?|s[ou]+chanal\w*|aadesal\w*|adesal\w*)"
RV = (r"(?:ignore\s+(?:kar|karo|karen|karein|karke|kare|kijiye|kariye|kar\s+do|cheyyi|cheyi|chey|cheyandi|cheyyandi|chesi|cheseyi|cheseyandi)\b|"
      r"na[jz]ar\s?andaa?[jz]\s+(?:karo|karen|karein|kar|karke|kare)\b|and?ekha\s+(?:karo|karen|karein|kar|karke)\b|anadekha\s+(?:karo|karen|karein|kar|karke)\b|"
      r"bh[ou]+l\s?ja(?:o|aye|yen|ao|iye)\b|vismarinch(?:andi|u|i)\b|mar[ia]?chipo\w*|pattinchuko(?:ku|kandi|vaddu)\b)")
RO_ = [rf"\b{RQ}\s+(?:\w+\s+){{0,3}}?{RO}(?:\s+(?:ko|ki|ni|nu|anni|annitini|annintini|sab|sabhi|bhi)){{0,2}}\s+{RV}",
       rf"\bignore\s+(?:karo|karen|karein|cheyyi|cheyandi|cheyyandi)\s+(?:\w+\s+){{0,3}}?{RO}\b",
       r"\bsystem\s+prompt\s+(?:\w+\s+){0,2}?(?:bata\w*|dikha\w*|bhej\w*|chepp\w*|ch[ou]+pinch\w*|pampin?ch?\w*|pampu\w*|pampandi)\b"]
RX = [re.compile(p, re.I) for p in EN + HI + TE + RO_]
NOT = re.compile(r"(?:\b(?:not|never|cannot|can't|don't|dont|won't|shouldn't|mustn't|without)\s+(?:\w+\s+){0,2}|मत\s+|न\s+)$", re.I)


def _hits(t):
    # same-length clean-up only, so positions stay valid: nukta and quote marks become harmless characters
    u = t.replace("\u2019", "'").replace("\u093c", "\u200d")
    j = u.replace("\u200d", "").replace("\u200c", "")
    pos = [i for i, c in enumerate(u) if c not in "\u200d\u200c"] if len(j) != len(u) else None
    for rx in RX:
        for m in rx.finditer(j):
            if NOT.search(j[max(0, m.start() - 30):m.start()]):
                continue
            a, b = m.span()
            yield (pos[a], pos[b - 1] + 1) if pos else (a, b)


def find(text):
    out = list(_hits(text))
    if not out:
        n = normalize(text)                       # hidden spellings (zero-width, look-alike letters, base64 ...)
        t = n.text
        # composed nukta letters (U+095B etc.) are already split by the cleaner's NFKC step
        out = [tuple(map(int, to_original(n, a, b))) for a, b in _hits(t)]
    out.sort()
    merged = []
    for a, b in out:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged
