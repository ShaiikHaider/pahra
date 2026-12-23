"""All word error rates again with the current eval_media.wer (its word splitting was fixed for Indic vowel signs on Day 13,
so rates saved before and after the fix cannot be compared). -> results/day13/wer_same_formula.json"""
import ast, json, unicodedata
from pathlib import Path
R = Path(__file__).resolve().parents[1]
src = ast.parse((R / "scripts/eval_media.py").read_text(encoding="utf-8")); ns = {"unicodedata": unicodedata}
import re; ns["re"] = re
exec(compile(ast.Module([n for n in src.body if isinstance(n, ast.FunctionDef) and n.name in ("_words", "wer")], []), "wer", "exec"), ns)
wer, out = ns["wer"], {}
rows = lambda p: [json.loads(l) for l in open(R / p, encoding="utf-8")]
for n in ("media_en", "media_hi_v", "media_te_v", "media_hi_v_indic", "media_te_v_indic"):
    d = {(r["i"], r["mode"]): r["text"] for r in rows(f"results/day12/{n}_rows.jsonl")}
    for m in ("image", "voice"):
        k = [i for i, x in d if x == m]
        if k: out[f"{n}/{m}"] = sum(wer(d[(i, "text")], d[(i, m)]) for i in k) / len(k)
for n in ("kathbath_hi", "kathbath_te", "kathbath_hi_indic", "kathbath_te_indic"):
    q = rows(f"results/day13/{n}_rows.jsonl"); out[n] = sum(wer(r["ref"], r["asr"]) for r in q) / len(q)
for k, v in out.items(): print(f"{k:26} {100*v:.1f}%")
json.dump(out, open(R / "results/day13/wer_same_formula.json", "w"), indent=1)
