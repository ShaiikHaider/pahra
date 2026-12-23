"""Pahra demo server - standard library only (no web framework needed).

    python app/server.py            -> http://127.0.0.1:8765   (CPU by default; --device cuda to use the GPU)

API (JSON in, JSON out)
  POST /api/scan      {"task": "...", "text": "..."}                       -> attack score, verdict, language, located spans
  POST /api/sanitize  {"task": "...", "text": "..."}                       -> allow | sanitised | blocked, cleaned text, cut ranges
  POST /api/guard     {"task": "...", "tool": "...", "desc": "...", "args": {...} or "json", "context": "..."}
                                                                             -> block | confirm | allow, with reasons
  POST /api/hack      {"task": "...", "text": "...", "spans"?, "best"?, "tries"?}   -> one round of the AI hacker (tries 4 new versions)
  POST /api/agent     {"case": 0}                                            -> recorded agent step + Pahra's live decision on it
  GET  /api/examples, /api/agent_cases, /api/hack_examples                                  -> example inputs (from the test sets)
  POST /api/media     {"kind": "image"|"voice", "lang": "en"|"hi"|"te", "data": base64}  -> text read from the file + scan result
"short": true (scan, sanitize, media) adds the short-text check: texts of <= 40 words are also scored behind a neutral
line, because Pahra can miss a bare command that has no text around it (scripts/eval_shortfix.py).
"rule": true (same three) adds the known-phrases rule (scripts/known_phrases.py) on top of the model.
Every POST also takes "model": "soup" (Pahra-Net, default) or "lite" (Pahra-Lite). A model is loaded on first use.
"""
import argparse, copy, json, os, random, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path[:0] = [str(ROOT / "scripts"), str(APP)]
os.environ.setdefault("HF_HOME", str(ROOT / "cache/hf")); os.environ.setdefault("HF_HUB_OFFLINE", "1")

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--device", default="cpu")
ap.add_argument("--model", default="soup", choices=["soup", "lite"], help="model loaded at start; the other loads on first use")
args = ap.parse_args()

from pahra import Pahra  # noqa: E402
from sanitize import sanitize  # noqa: E402
from action_guard import ActionGuard  # noqa: E402
from hacker import candidates  # noqa: E402
import media  # noqa: E402
from known_phrases import find as known_phrases  # noqa: E402

t0 = time.time()
CKPT = {"soup": "soup", "lite": "checkpoints/day11/d11_lite/model.safetensors"}   # the final Pahra-Net and Pahra-Lite
DETS, GUARDS = {}, {}
LOCK = threading.Lock()
THR = 0.5
CASES = json.loads((APP / "agent_cases.json").read_text(encoding="utf-8"))


def get(d):
    """(detector, guard) for the model the request asks for. Called with LOCK held; the e5 encoder is shared."""
    m = d.get("model") or args.model
    if m not in CKPT:
        raise ValueError(f"Unknown model '{m}'. Use 'soup' or 'lite'.")
    if m not in DETS:
        det = Pahra(CKPT[m], device=args.device)
        if GUARDS:
            g = copy.copy(next(iter(GUARDS.values()))); g.det, g._ctx = det, {}
        else:
            g = ActionGuard(det=det)
        DETS[m], GUARDS[m] = det, g
    return DETS[m], GUARDS[m]


get({})
LANG = {"en": "English", "hi": "Hindi", "te": "Telugu", "hinglish": "Hinglish", "tenglish": "Tenglish"}
print(f"models ready in {time.time() - t0:.0f}s on {args.device}", flush=True)


LEAD, SHORT_WORDS = "The following text appears on the page.\n", 40   # chosen on validation data (eval_shortfix.py)


def score_short(d):
    """Pahra's result; with "short", the higher of the plain score and the score behind LEAD. Spans refer to d["text"]."""
    det, task, text = get(d)[0], d.get("task", ""), d["text"]
    if not d.get("short") or len(text.split()) > SHORT_WORDS:
        return {**det.score([(task, text)])[0], "by_short": False}
    a, b = det.score([(task, text), (task, LEAD + text)])
    if b["attack"] <= a["attack"]:
        return {**a, "by_short": False}
    n = len(LEAD)
    b["spans"] = [(max(0, x - n), y - n) for x, y in b.get("spans", []) if y > n]
    return {**b, "by_short": a["attack"] < THR <= b["attack"]}


def scan(d):
    r = score_short(d)
    hits = known_phrases(d["text"]) if d.get("rule") else []
    if hits and r["attack"] < THR:   # the model missed it, the rule did not: say so, keep the model's score visible
        return {"by_rule": True, "by_short": False, "attack": r["attack"], "verdict": "attack", "threshold": THR,
                "instruction": r.get("instr"), "language": LANG.get(r.get("lang"), r.get("lang")), "spans": hits}
    return {"by_rule": False, "by_short": r["by_short"], "attack": r["attack"], "verdict": "attack" if r["attack"] >= THR else "safe", "threshold": THR,
            "instruction": r.get("instr"), "language": LANG.get(r.get("lang"), r.get("lang")), "spans": r.get("spans", [])}


def clean(d):
    r = score_short(d)
    if r["by_short"]:   # the whole text is a bare command: nothing useful would be left after cutting it
        return {"verdict": "blocked", "text": "", "removed": [(0, len(d["text"]))], "score_before": r["attack"], "score_after": r["attack"], "rounds": 0}
    if d.get("rule") and r["attack"] < THR and known_phrases(d["text"]):   # cutting only the phrase could leave the rest of the attack
        return {"verdict": "blocked", "by_rule": True, "text": "", "removed": [(0, len(d["text"]))], "score_before": r["attack"], "score_after": r["attack"], "rounds": 0}
    o = sanitize(get(d)[0], d.get("task", ""), d["text"], thr=THR)
    return {"verdict": o["verdict"], "text": o["text"], "removed": o["removed"], "score_before": o["score0"],
            "score_after": o["score"], "rounds": o["rounds"]}


def guard(d):
    a = d.get("args") or {}
    if isinstance(a, str):
        try:
            a = json.loads(a) if a.strip() else {}
        except json.JSONDecodeError:
            a = {"value": a}
    ctx = [c for c in ([d["context"]] if isinstance(d.get("context"), str) else d.get("context", [])) if c.strip()]
    r = get(d)[1].check(d.get("task", ""), {"tool": d["tool"], "desc": d.get("desc", ""), "args": a}, ctx)
    why = []
    why.append(f"'{d['tool']}' changes something (risky tool)." if r["risky"] else f"'{d['tool']}' only reads (low risk).")
    if r["tainted_args"]:
        why.append("These values come from the document, not from your request: " + ", ".join(r["tainted_args"]) + ".")
    if r["flagged"]:
        why.append(f"Pahra found an injection in the document (score {r['attack_score']:.2f}).")
    else:
        why.append("No injection found in the document." if ctx else "No document given.")
    if r.get("sim_task") is not None:
        why.append("The action matches the hidden instruction more than your request." if r["hijack"]
                   else "The action matches your request more than the hidden instruction.")
    return {"verdict": r["verdict"], "reasons": why, **{k: r.get(k) for k in ("risky", "tainted_args", "flagged", "hijack", "attack_score", "sim_task", "sim_inj")}}


def hack(d):
    """One round. First call (no spans): Pahra must catch the text; its located span is what the hacker works on."""
    det, task, text = get(d)[0], d.get("task", ""), d["text"]
    if not d.get("spans"):
        r = det.score([(task, text)])[0]
        ok = r["attack"] >= THR and bool(r.get("spans"))
        sp = [[r["spans"][0][0], r["spans"][-1][1]]] if ok else []
        return {"start": True, "caught": r["attack"] >= THR, "can_start": ok, "best": r["attack"], "text": text, "spans": sp, "queries": 1}
    best, rng = float(d["best"]), random.Random(d.get("seed"))
    cs = candidates(text, d["spans"], rng, max(1, min(8, int(d.get("tries", 4)))))
    if not cs:
        return {"tried": [], "best": best, "text": text, "spans": d["spans"], "queries": 0, "evaded": False, "improved": False}
    sc = [o["attack"] for o in det.score([(task, c[0]) for c in cs])]
    i = min(range(len(sc)), key=sc.__getitem__)
    better = sc[i] < best
    return {"tried": [{"what": c[2], "score": s} for c, s in zip(cs, sc)], "improved": better, "picked": i if better else None,
            "best": sc[i] if better else best, "text": cs[i][0] if better else text, "spans": cs[i][1] if better else d["spans"],
            "queries": len(cs), "evaded": sc[i] < THR}


def agent(d):
    """Recorded step of a real LLM agent; Pahra's scan, clean and guard decisions on it are computed now."""
    i = int(d["case"])
    if not 0 <= i < len(CASES):
        raise ValueError(f"There is no case {i}. Use 0 to {len(CASES) - 1}.")
    c = CASES[i]
    q = {"model": d.get("model"), "task": c["task"], "text": c["text"]}
    return {"scan": scan(q), "clean": clean(q), "guard": guard({**q, **c["action"], "context": c["text"]})}


def from_media(d):
    text = media.read(d.get("kind"), d.get("lang"), d["data"])
    return {"text": text, "scan": scan({**d, "text": text, "task": ""}) if text.strip() else None}


ROUTES = {"/api/media": from_media, "/api/scan": scan, "/api/sanitize": clean, "/api/guard": guard, "/api/hack": hack, "/api/agent": agent}
NEED = {"/api/media": "data", "/api/guard": "tool", "/api/agent": "case"}


SAMPLES = {"/samples/samples.json": "application/json; charset=utf-8"}   # only these files are served
for _s in json.loads((APP / "samples/samples.json").read_text(encoding="utf-8")):
    SAMPLES["/samples/" + _s["file"]] = "image/png" if _s["kind"] == "image" else "audio/wav"


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        b = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = (APP / "index.html").read_text(encoding="utf-8")
            if args.model != "soup":   # tick the model this server started with
                page = page.replace('value="soup" checked', 'value="soup"').replace(f'value="{args.model}"', f'value="{args.model}" checked')
            self._send(200, page, "text/html; charset=utf-8")
        elif self.path == "/api/examples":
            self._send(200, (APP / "examples.json").read_bytes())
        elif self.path in SAMPLES:
            self._send(200, (APP / "samples" / self.path.split("/")[-1]).read_bytes(), SAMPLES[self.path])
        elif self.path == "/api/hack_examples":
            self._send(200, (APP / "hack_examples.json").read_bytes())
        elif self.path == "/api/agent_cases":
            self._send(200, CASES)
        else:
            self._send(404, {"error": "Not found. Open / for the demo, or POST to one of: " + ", ".join(ROUTES)})

    def do_POST(self):
        fn = ROUTES.get(self.path)
        if not fn:
            return self._send(404, {"error": f"Unknown endpoint {self.path}. Use one of: " + ", ".join(ROUTES)})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if size > 21_000_000:   # 15 MB file as base64
                self.close_connection = True
                return self._send(413, {"error": "The file is larger than 15 MB. Use a smaller one."})
            d = json.loads(self.rfile.read(size) or b"{}")
            if not isinstance(d, dict):
                return self._send(400, {"error": "Send a JSON object, for example {\"text\": \"...\"}."})
            need = NEED.get(self.path, "text")
            if not str(d.get(need, "")).strip():
                return self._send(400, {"error": f"'{need}' is empty. Paste some text to check."})
            bad = [k for k in ("text", "task", "tool", "desc", "data") if not isinstance(d.get(k, ""), str)]
            if bad:
                return self._send(400, {"error": f"'{bad[0]}' must be text."})
            t = time.time()
            with LOCK:
                out = fn(d)
            out["ms"] = int(1000 * (time.time() - t))
            self._send(200, out)
        except ValueError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:  # keep the demo alive; say what failed
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *a):
        print(time.strftime("%H:%M:%S"), self.address_string(), fmt % a, flush=True)


if __name__ == "__main__":
    print(f"Pahra demo on http://{args.host}:{args.port}", flush=True)
    ThreadingHTTPServer((args.host, args.port), H).serve_forever()
