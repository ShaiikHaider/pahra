"""Save the model soup (0.5 x Day 9 + 0.5 x v2) as one bf16 checkpoint: checkpoints/day10/soup/model.safetensors (CPU, ~1 min)."""
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
ROOT = Path(__file__).resolve().parents[1]
a = load_file(str(ROOT / "checkpoints/day9/d9_pahra/model.safetensors"))
b = load_file(str(ROOT / "checkpoints/day10/d10_adv/model.safetensors"))
assert set(a) == set(b)
out = ROOT / "checkpoints/day10/soup"; out.mkdir(parents=True, exist_ok=True)
save_file({k: (0.5 * a[k].float() + 0.5 * b[k].float()).to(torch.bfloat16).contiguous() for k in a}, str(out / "model.safetensors"))
print("saved", out / "model.safetensors")
