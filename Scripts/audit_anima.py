import os
import urllib.request
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
import torch

api = HfApi()
files = [f for f in api.list_repo_files("circlestone-labs/Anima") if "split_files/" in f]
print("HF files:", [f for f in files if "1.1" in f or "vae" in f or "text_encoders" in f])

path = hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors")
sd = load_file(path, device="cpu")
print("Total tensors:", len(sd), "Total GB:", round(sum(t.numel() * t.element_size() for t in sd.values()) / 1e9, 3))

sample_keys = sorted(sd.keys())
print("First 10 keys:", sample_keys[:10])
b0 = [k for k in sample_keys if "blocks.0." in k]
print("Block 0 keys:", len(b0))
for k in b0:
    t = sd[k].float()
    print(f"  {k}: {tuple(t.shape)} {sd[k].dtype} max={t.abs().max():.4f} std={t.std():.4f}")

non_blk = [k for k in sample_keys if "blocks." not in k]
print("Non-block keys:", len(non_blk))
for k in non_blk[:60]:
    t = sd[k].float()
    print(f"  {k}: {tuple(t.shape)} {sd[k].dtype} max={t.abs().max():.4f} std={t.std():.4f}")

top_w = sorted(((float(v.float().abs().max()), k, tuple(v.shape)) for k, v in sd.items()), reverse=True)[:20]
print("Top 20 weight abs_max:")
for mx, k, shp in top_w:
    print(f"  {mx:8.4f} {k} {shp}")

for rel in ["comfy/ldm/anima/model.py", "comfy/ldm/cosmos/predict2.py"]:
    url = "https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/" + rel
    txt = urllib.request.urlopen(url).read().decode("utf-8")
    print("===", rel, "===")
    print(txt)
