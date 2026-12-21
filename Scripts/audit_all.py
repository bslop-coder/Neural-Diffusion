from huggingface_hub import hf_hub_download
from safetensors import safe_open

for path_in_repo, label in [
    ("split_files/diffusion_models/anima-turbo-v1.1.safetensors", "ANIMA_DIT"),
    ("split_files/vae/qwen_image_vae.safetensors", "QWEN_VAE"),
    ("split_files/text_encoders/qwen_3_06b_base.safetensors", "QWEN3_06B"),
]:
    p = hf_hub_download("circlestone-labs/Anima", path_in_repo)
    with safe_open(p, framework="pt", device="cpu") as f:
        ks = sorted(f.keys())
        print(f"=== {label}: {len(ks)} keys ===")
        for k in ks:
            if any(x in k for x in ["blocks.0.", "llm_adapter.blocks.0.", "decoder.middle", "decoder.head", "layers.0."]) or ("blocks." not in k and "layers." not in k and "decoder." not in k and "encoder." not in k):
                sl = f.get_slice(k)
                print(f"  {k}: {sl.get_shape()} {sl.get_dtype()}")
        if label == "QWEN_VAE":
            for k in ks:
                if "decoder." in k and ("upsamples.0." in k or "upsamples.1." in k or "conv1" in k or "head" in k or "middle" in k):
                    sl = f.get_slice(k)
                    print(f"  {k}: {sl.get_shape()} {sl.get_dtype()}")
