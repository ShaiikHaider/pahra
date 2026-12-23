"""Download what the demo needs: the two Pahra checkpoints and the tokenizer/config files of their base encoders.

    python scripts/get_models.py            # both models
    python scripts/get_models.py --lite     # Pahra-Lite only (about 235 MB)

Set PAHRA_HF_USER if the checkpoints live under another Hugging Face account."""
import argparse, os, shutil
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
USER = os.environ.get("PAHRA_HF_USER", "pahra")
ap = argparse.ArgumentParser(); ap.add_argument("--lite", action="store_true"); a = ap.parse_args()
CK = [("pahra-small", "checkpoints/day11/d11_lite")] + ([] if a.lite else [("pahra-base", "checkpoints/day10/soup")])
for repo, d in CK:
    out = ROOT / d; out.mkdir(parents=True, exist_ok=True)
    shutil.copy(hf_hub_download(f"{USER}/{repo}", "model.safetensors"), out / "model.safetensors"); print("saved", out)
SMALL = ["*.json", "*.model", "*.txt"]
# the action guard uses the full e5 encoder, so its weights are needed too
snapshot_download("intfloat/multilingual-e5-small", local_dir=ROOT / "models/me5-small", allow_patterns=SMALL + ["model.safetensors"], ignore_patterns=["onnx/*", "openvino/*"])
if not a.lite:
    snapshot_download("microsoft/mdeberta-v3-base", local_dir=ROOT / "models/mdeberta-v3-base", allow_patterns=SMALL)
print("done")
