"""Day 6 prep: real (human-written) Hindi / Telugu text from the Aya dataset (Apache-2.0), kept as safe-text source.
Writes data/raw/aya/aya_hi_te.jsonl with fields: id, lang, script, inputs, targets, annotation_type."""
import json, re
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/aya"
OUT.mkdir(parents=True, exist_ok=True)
p = hf_hub_download("CohereLabs/aya_dataset", "data/train-00000-of-00001.parquet", repo_type="dataset", local_dir=OUT)
df = pd.read_parquet(p)
print(df.columns.tolist(), len(df))
print(df["language"].value_counts().filter(regex="(?i)hindi|telugu|hinglish|english").to_dict())
DEV = re.compile(r"[ऀ-ॿ]"); TEL = re.compile(r"[ఀ-౿]")
keep = df[df["language"].str.contains("Hindi|Telugu", case=False, regex=True)]
n = 0
with open(OUT / "aya_hi_te.jsonl", "w", encoding="utf-8") as f:
    for i, r in keep.iterrows():
        txt = f"{r['inputs']}\n{r['targets']}"
        script = "deva" if DEV.search(txt) else "telu" if TEL.search(txt) else "latin"
        f.write(json.dumps({"id": f"aya-{i}", "lang": r["language"], "script": script, "inputs": r["inputs"],
                            "targets": r["targets"], "annotation_type": r.get("annotation_type")}, ensure_ascii=False) + "\n")
        n += 1
print("kept", n, keep.groupby("language").size().to_dict())
