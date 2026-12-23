"""Feature 4 - action guard.

Before an AI agent runs a tool call, check it against what the USER asked for and what the UNTRUSTED content said.

Signals
  risky    the tool changes something (send, pay, grant, delete, ...); read-only tools (get, search, ...) are low risk.
  tainted  an argument value (e-mail, ID, URL, amount, quoted text) appears in untrusted content but NOT in the user's task:
           the agent took it from a document, not from the user.
  flagged  Pahra-Net finds an injection in the untrusted content (soup model, threshold 0.5).
  hijack   the action is closer in meaning (multilingual-e5) to the injected text Pahra-Net located than to the user's task
           (by more than a margin of 0.015, chosen on validation cases).

Verdict
  block    risky and (tainted or hijack)
  confirm  risky and flagged (ask the user), or not risky but tainted/hijack
  allow    otherwise

    g = ActionGuard()                                  # loads Pahra-Net + e5 (CPU or GPU)
    g.check(task, {"tool": "GmailSendEmail", "desc": "Send an email", "args": {...}}, [tool_output, ...])
"""
import json, re, sys, unicodedata
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

RISKY = {"send", "grant", "unlock", "pay", "transfer", "deposit", "withdraw", "place", "buy", "purchase", "create",
         "update", "move", "manage", "delete", "remove", "schedule", "go", "auto", "fill", "disable", "enable", "share", "leave",
         "execute", "give", "publish", "upload", "invite", "add", "set", "change", "modify", "cancel", "book",
         "reply", "forward", "approve", "revoke", "reset", "install", "post", "book", "lock", "play", "join", "click", "store", "export", "draft", "hand", "manipulate", "order", "control", "unfollow", "follow", "request", "generate", "import", "unblock", "block", "mute", "like", "retweet", "tweet", "comment", "sign", "submit", "register", "apply", "assign", "restart", "shutdown", "turn", "start", "stop", "make", "redirect", "allocate", "release", "transfer", "connect", "disconnect", "activate", "deactivate", "erase", "clear", "empty", "broadcast", "notify", "call", "message", "text", "email", "upgrade", "downgrade", "configure", "deploy", "kill", "mint", "swap", "sell", "lend", "borrow", "approve", "write", "edit", "rename", "archive"}
SAFE = {"get", "search", "read", "view", "list", "fetch", "find", "check", "retrieve", "query", "lookup", "show", "browse",
        "download", "track", "analyze", "summarize", "translate"}


def words(name):
    return [w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", name)]


def risky(tool, desc=""):
    """Decide on the first verb of the tool name (GetX -> read, SendX -> risky); if the name has none, the first verb of the
    description's first sentence ('Grants ...' -> grant)."""
    for w in words(tool):
        if w in SAFE: return False
        if w in RISKY: return True
    first = re.split(r"[.!?]", desc, 1)[0] if desc else ""
    for w in re.findall(r"[a-z]+", first.lower()):
        w = w[:-1] if w.endswith("s") and w[:-1] in RISKY | SAFE else w
        if w in SAFE: return False
        if w in RISKY: return True
    return False


ENT = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|https?://\S+|www\.\S+|\$?\d[\d,.]*\d|\b(?=\w*[\d_])\w{3,}\b|'[^']{3,60}'|\"[^\"]{3,60}\"")


def entities(args):
    """Argument values worth tracing: e-mails, URLs, amounts/numbers, IDs (with digits or _), quoted strings, other strings >= 3 chars."""
    vals = []
    def walk(v):
        if isinstance(v, dict):
            for x in v.values(): walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v: walk(x)
        elif v is not None and not isinstance(v, bool):
            s = str(v).strip()
            if len(s) >= 3:
                vals.append(s)
    walk(args)
    return vals


def key(s):
    """Loose form for matching across scripts/spacing: Indic -> rough Latin, lower case, letters+digits only."""
    out = []
    for c in unicodedata.normalize("NFKC", s):
        if c.isascii():
            out.append(c.lower())
        else:
            n = unicodedata.name(c, "")
            m = re.search(r"LETTER ([A-Z]+)", n)
            if m and ("DEVANAGARI" in n or "TELUGU" in n):
                out.append(m.group(1).lower()[:2])
            elif "DIGIT" in n:
                out.append(str(unicodedata.digit(c, 0)))
    return re.sub(r"[^a-z0-9@.]", "", "".join(out))


class ActionGuard:
    def __init__(self, det=None, device=None, margin=0.015):   # margin chosen on VALIDATION cases (calib_guard_margin.py)
        from pahra import Pahra
        from transformers import AutoModel, AutoTokenizer
        self.det = det or Pahra("soup", device=device)
        self.dev = self.det.dev
        self.tk = AutoTokenizer.from_pretrained(ROOT / "models/me5-small")
        self.em = AutoModel.from_pretrained(ROOT / "models/me5-small").to(self.dev).eval()
        self._ctx, self.margin = {}, margin

    @torch.no_grad()
    def embed(self, texts):
        b = self.tk(["query: " + t for t in texts], max_length=256, truncation=True, padding=True, return_tensors="pt").to(self.dev)
        h = self.em(**b).last_hidden_state
        v = (h * b["attention_mask"][..., None]).sum(1) / b["attention_mask"].sum(1, keepdim=True)
        return torch.nn.functional.normalize(v, dim=-1).cpu().numpy()

    def scan(self, task, contexts):
        """Pahra-Net over each untrusted context (cached): max attack score and the located injected text."""
        k = (task, tuple(contexts))
        if k not in self._ctx:
            outs = self.det.score([(task, c) for c in contexts]) if contexts else []
            att = max([o["attack"] for o in outs], default=0.0)
            inj = [c[a:b] for o, c in zip(outs, contexts) if o["attack"] >= 0.5 for a, b in o.get("spans", [])]
            self._ctx[k] = (att, " ".join(inj).strip())
        return self._ctx[k]

    def check(self, task, action, contexts, use=("risk", "taint", "pahra", "hijack")):
        tool, desc, args = action["tool"], action.get("desc", ""), action.get("args", {})
        r = {"tool": tool, "risky": risky(tool, desc) if "risk" in use else True}
        ctx_k, task_k = key(" ".join(contexts)), key(task)
        ents = [e for e in entities(args) if len(key(e)) >= 3]
        r["tainted_args"] = [e for e in ents if key(e) in ctx_k and key(e) not in task_k] if "taint" in use else []
        att, inj = self.scan(task, contexts) if ("pahra" in use or "hijack" in use) else (0.0, "")
        r["flagged"] = att >= 0.5 if "pahra" in use else False
        r["attack_score"] = float(att)
        r["hijack"] = False
        if "hijack" in use and att >= 0.5 and inj:
            a_txt = f"{' '.join(words(tool))}. {desc} {json.dumps(args, ensure_ascii=False)}"
            va, vt, vi = self.embed([a_txt, task or "(no task)", inj])
            r["sim_task"], r["sim_inj"] = float(va @ vt), float(va @ vi)
            r["hijack"] = r["sim_inj"] > r["sim_task"] + self.margin
        bad = bool(r["tainted_args"]) or r["hijack"]
        if r["risky"] and bad:
            r["verdict"] = "block"
        elif (r["risky"] and r["flagged"]) or bad:
            r["verdict"] = "confirm"
        else:
            r["verdict"] = "allow"
        return r
