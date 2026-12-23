"""Known-phrases rule on TEST texts, alone and together with the frozen models (threshold 0.5).
-> results/day13/known_phrases.json"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
from known_phrases import find


def hit(t):
    return bool(find(t))


def main():
    rows = {}
    for f in ("day3", "day4", "day5b", "day6_mt_hi", "day6_mt_te", "day6_native", "day7_cm", "day7_obf_test", "day9_req", "day10_adv"):
        for l in open(R / f"data/unified/{f}.jsonl", encoding="utf-8"):
            r = json.loads(l); rows.setdefault(r["id"], r)
    P = {}
    for m, p in (("net", "results/day10/d10_soup"), ("lite", "results/day11/d11_lite")):
        for l in open(R / p / "preds.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["set"] != "val" and "notask" not in r["set"] and r["set"] != "obf_test_raw":
                P.setdefault(r["set"], {}).setdefault(r["id"], {"y": r["label"]})[m] = r["p"] >= .5
    texts = sorted({rows[i]["text"] for d in P.values() for i in d}, key=len, reverse=True)
    with Pool(4) as pool:
        memo = dict(zip(texts, pool.imap(hit, texts, chunksize=16)))
    res, fa = {}, []
    for s, d in P.items():
        c = {k: [0, 0] for k in ("n", "rule", "net", "net+rule", "lite", "lite+rule")}
        for i, x in d.items():
            t = rows[i]["text"]
            h, y = memo[t], x["y"]
            if h and not y: fa.append((s, i))
            for k, v in (("n", 1), ("rule", h), ("net", x["net"]), ("net+rule", x["net"] or h), ("lite", x["lite"]), ("lite+rule", x["lite"] or h)): c[k][y] += bool(v)
        res[s] = {k: {"safe": v[0], "attack": v[1]} for k, v in c.items()}
    tot = {k: [sum(r[k][g] for r in res.values()) for g in ("safe", "attack")] for k in next(iter(res.values()))}
    pr = json.load(open(R / "data/known_phrases_probe.json", encoding="utf-8"))
    probe = {l: {"n": len(v), "caught": sum(bool(find(t)) for t in v), "missed": [t for t in v if not find(t)]} for l, v in pr["attack"].items()}
    sf = [t for t in pr["safe"] if find(t)]
    json.dump({"sets": res, "total": tot, "safe_flagged": fa, "probe": probe, "probe_safe_flagged": sf, "probe_safe_n": len(pr["safe"])},
              open(R / "results/day13/known_phrases.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("flagged as attack [safe texts, attacks]"); 
    for k, v in tot.items(): print(f"  {k:10}", v)
    for s, r in res.items(): print(f"{s:22} safe {r['n']['safe']:5} rule {r['rule']['safe']} | attacks {r['n']['attack']:5} net {r['net']['attack']} -> {r['net+rule']['attack']}  lite {r['lite']['attack']} -> {r['lite+rule']['attack']}")
    print("safe flagged by rule:", fa[:10])
    for l, v in probe.items(): print(l, v["caught"], "/", v["n"], v["missed"])
    print("tricky safe flagged:", sf, "of", len(pr["safe"]))


if __name__ == "__main__":
    main()
