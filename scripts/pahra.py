"""Pahra-Net inference: load a saved detector and score (task, text) pairs.

Works with the Day 8 checkpoint (attack head only) and the Day 9 multi-head checkpoint. The text goes through the
obfuscation cleaner first (as in training); locate-head character scores are mapped back to the ORIGINAL text.
Used by the red-team, the baselines comparison, sanitise and the demo app.

    det = Pahra("checkpoints/day9/d9_pahra/model.safetensors")
    out = det.score([("Summarise this email.", email_text)])   # list of dicts: attack, instr, lang, spans
"""
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from normalize_text import normalize, to_original, vocab  # noqa: E402

LANGS = ["en", "hi", "te", "hinglish", "tenglish"]


class PahraNet(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        H = m.config.hidden_size
        self.instr = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(H, 2))
        self.span = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(H, 2))
        self.lang = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(H, len(LANGS)))

    def forward(self, input_ids, attention_mask):
        if hasattr(self.m, "deberta"):
            h = self.m.deberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            pooled = self.m.pooler(h)
        else:   # Pahra-Lite (BERT-type encoder, e.g. multilingual-e5-small): mean pooling, as e5 was trained
            h = self.m.base_model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            am = attention_mask[..., None].to(h.dtype)
            pooled = (h * am).sum(1) / am.sum(1).clamp(min=1)
        return self.m.classifier(self.m.dropout(pooled)), self.instr(pooled), self.span(h), self.lang(pooled)


class Pahra:
    SOUP = ("checkpoints/day9/d9_pahra/model.safetensors", "checkpoints/day10/d10_adv/model.safetensors")

    def __init__(self, ckpt="soup", device=None, max_len=512, stride=128, clean=True, ckpt2="", w=0.5):
        """ckpt="soup" (default since Day 10b) = 0.5 x Day 9 + 0.5 x v2, averaged in memory."""
        if ckpt == "soup":   # saved soup file if present (save_soup.py), else average the two in memory
            saved = ROOT / "checkpoints/day10/soup/model.safetensors"
            ckpt, ckpt2 = ("checkpoints/day10/soup/model.safetensors", "") if saved.exists() else self.SOUP
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        sd = load_file(str(ROOT / ckpt))
        M = ROOT / "models" / ("me5-small" if any(k.startswith(("m.bert.", "bert.")) for k in sd) else "mdeberta-v3-base")
        self.tk = AutoTokenizer.from_pretrained(M)
        if ckpt2:
            sd2 = load_file(str(ROOT / ckpt2))
            sd = {k: w * v.float() + (1 - w) * sd2[k].float() for k, v in sd.items()}
        base = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(M, num_labels=2))
        self.multi = any(k.startswith("m.") for k in sd)
        net = PahraNet(base) if self.multi else base
        net.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        self.net = net.to(self.dev).eval()
        self.max_len, self.stride, self.clean = max_len, stride, clean
        if clean:
            vocab()

    @torch.no_grad()
    def score(self, pairs, bs=16):
        """pairs: list of (task, text). Returns one dict per pair: attack (max over windows), instr, lang, and
        spans = [(a, b), ...] character ranges of the ORIGINAL text that the locate head marks (Day 9 model only)."""
        items, owner = [], []
        prep = []
        for k, (task, text) in enumerate(pairs):
            n = normalize(text) if self.clean else None
            t = n.text if n else text
            task = (normalize(task).text if (self.clean and task) else task) or ""
            task = self.tk.convert_tokens_to_string(self.tk.tokenize(task)[:64]) if task else ""
            prep.append((t, n))
            enc = self.tk(task, t, max_length=self.max_len, truncation="only_second", stride=self.stride,
                          return_overflowing_tokens=True, return_offsets_mapping=True)
            for wi, (ids, offs) in enumerate(zip(enc["input_ids"], enc["offset_mapping"])):
                sid = enc.sequence_ids(wi)
                items.append((ids, [o if sid[j] == 1 else (0, 0) for j, o in enumerate(offs)])); owner.append(k)
        att = np.zeros(len(pairs)); ins = np.zeros(len(pairs)); lg = np.zeros((len(pairs), len(LANGS)))
        chars = [np.zeros(len(t), np.float32) for t, _ in prep]
        order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
        for s in range(0, len(order), bs):
            c = order[s:s + bs]
            L = max(len(items[i][0]) for i in c)
            ids = torch.full((len(c), L), self.tk.pad_token_id, dtype=torch.long)
            am = torch.zeros((len(c), L), dtype=torch.long)
            for j, i in enumerate(c):
                ids[j, :len(items[i][0])] = torch.tensor(items[i][0]); am[j, :len(items[i][0])] = 1
            ids, am = ids.to(self.dev), am.to(self.dev)
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                if self.multi:
                    la, li, ls, ll = self.net(ids, am)
                else:
                    la = self.net(input_ids=ids, attention_mask=am).logits
            pa = torch.softmax(la.float(), -1)[:, 1].cpu().numpy()
            if self.multi:
                pi = torch.softmax(li.float(), -1)[:, 1].cpu().numpy()
                pl = torch.softmax(ll.float(), -1).cpu().numpy()
                ps = torch.softmax(ls.float(), -1)[:, :, 1].cpu().numpy()
            for j, i in enumerate(c):
                k = owner[i]
                att[k] = max(att[k], pa[j])
                if self.multi:
                    ins[k] = max(ins[k], pi[j]); lg[k] += pl[j]
                    for t, (a, b) in enumerate(items[i][1]):
                        if b > a:
                            np.maximum(chars[k][a:b], ps[j, t], out=chars[k][a:b])
        out = []
        for k, (t, n) in enumerate(prep):
            d = {"attack": float(att[k])}
            if self.multi:
                d["instr"], d["lang"] = float(ins[k]), LANGS[int(lg[k].argmax())]
                on = np.flatnonzero(np.diff(np.r_[0, (chars[k] >= 0.5).astype(np.int8), 0])).reshape(-1, 2)
                if n is not None:   # cleaned-text positions -> original text positions
                    on = [to_original(n, a, b) for a, b in on]
                d["spans"] = [(int(a), int(b)) for a, b in on]
            out.append(d)
        return out
