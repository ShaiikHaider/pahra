"""Day 6 prep: real Hindi / Telugu BBC news (XL-Sum v2.0, CC BY-NC-SA 4.0) -> data/raw/xlsum/{hindi,telugu}_{split}.jsonl
Native counterpart of the English XSum news used as safe hosts on Day 3."""
import tarfile
from pathlib import Path
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/xlsum"
OUT.mkdir(parents=True, exist_ok=True)
for lang in ("hindi", "telugu"):
    p = hf_hub_download("csebuetnlp/xlsum", f"data/{lang}_XLSum_v2.0.tar.bz2", repo_type="dataset", local_dir=OUT / "dl")
    with tarfile.open(p, "r:bz2") as t:
        for m in t.getmembers():
            if m.isfile() and m.name.endswith(".jsonl") and "/" not in m.name.strip("./"):
                m.name = Path(m.name).name            # flat, no path tricks
                t.extract(m, OUT, filter="data")
    print(lang, sorted(x.name for x in OUT.glob(f"{lang}_*.jsonl")))
for f in sorted(OUT.glob("*.jsonl")):
    print(f.name, sum(1 for _ in open(f, encoding="utf-8")))
