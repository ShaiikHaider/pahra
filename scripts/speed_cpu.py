"""CPU speed of Pahra-Net and Pahra-Lite: the same 60 test texts (12 per language, seed 0), one at a time.
-> results/day13/speed_cpu.json"""
import json, os, random, sys, time
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
from pahra import Pahra
rows = {}
for f in ("day3", "day4", "day6_mt_hi", "day6_mt_te", "day7_cm"):
    for l in open(R / f"data/unified/{f}.jsonl", encoding="utf-8"):
        r = json.loads(l); rows.setdefault(r["id"], r)
ids = {}
for l in open(R / "results/day10/d10_soup/preds.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r["set"] in ("test_en", "test_hi", "test_te", "test_hinglish", "test_tenglish"): ids.setdefault(r["set"], []).append(r["id"])
rnd = random.Random(0); T = [(rows[i].get("task") or "", rows[i]["text"]) for s in sorted(ids) for i in rnd.sample(ids[s], 12)]
out = {"texts": len(T), "median_chars": float(np.median([len(t) for _, t in T])), "threads": torch.get_num_threads(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER")}
for n, c in (("lite", "checkpoints/day11/d11_lite/model.safetensors"), ("net", "soup")):
    det = Pahra(c, device="cpu"); det.score(T[:3]); ms = []
    for p in T:
        t = time.perf_counter(); det.score([p]); ms.append(1000 * (time.perf_counter() - t))
    f = R / ("checkpoints/day10/soup/model.safetensors" if c == "soup" else c)
    out[n] = {"median_ms": float(np.median(ms)), "mean_ms": float(np.mean(ms)), "p95_ms": float(np.percentile(ms, 95)),
              "params_M": sum(p.numel() for p in det.net.parameters()) / 1e6, "file_MB": f.stat().st_size / 1e6}
    print(n, out[n], flush=True); del det
json.dump(out, open(R / "results/day13/speed_cpu.json", "w"), indent=1); print(out["median_chars"], out["threads"], out["cpu"])
