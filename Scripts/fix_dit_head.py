import os, urllib.request
import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from convert_dit import D, CTX, DH, TCTX, DiTStem, DiTBlk, ld_conv, safe_ln_ch, t_sin_vec

class DiTHeadFixed(nn.Module):
    def __init__(self, sd, hp, wp):
        super().__init__()
        p = "model.diffusion_model.final_layer"
        self.m1 = ld_conv(sd[f"{p}.adaln_modulation.1.weight"])
        self.m2 = ld_conv(sd[f"{p}.adaln_modulation.2.weight"])
        self.lin = ld_conv(sd[f"{p}.linear.weight"])
        self.hp, self.wp = hp, wp
    def forward(self, x, emb, lora):
        sh, sc = (self.m2(self.m1(F.silu(emb))) + lora[:, :2 * D, :, :]).chunk(2, dim=1)
        y = self.lin(safe_ln_ch(x) * (1.0 + sc) + sh)
        return y.view(1, 2, 2, 16, self.hp, self.wp).permute(0, 3, 4, 1, 5, 2).reshape(1, 16, self.hp * 2, self.wp * 2)

md = urllib.request.urlopen("https://raw.githubusercontent.com/Comfy-Org/ComfyUI/master/comfy/model_detection.py").read().decode()
lines = md.splitlines()
for i, ln in enumerate(lines):
    if '"anima"' in ln:
        print("=== model_detection.py ===")
        print("\n".join(lines[max(0, i-2):i+25]))
        break

os.makedirs("build/head_fix", exist_ok=True)
sd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors"), device="cpu")
head = DiTHeadFixed(sd, 32, 32).eval()
with torch.no_grad():
    htr = torch.jit.trace(head, (torch.randn(1, D, 1, 1024), torch.randn(1, D, 1, 1), torch.randn(1, 3 * D, 1, 1)))
ct.convert(htr, inputs=[ct.TensorType(name="x", shape=(1, D, 1, 1024), dtype=np.float16), ct.TensorType(name="emb", shape=(1, D, 1, 1), dtype=np.float16), ct.TensorType(name="lora", shape=(1, 3 * D, 1, 1), dtype=np.float16)], outputs=[ct.TensorType(name="v_pred", dtype=np.float16)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True).save("build/head_fix/dit_head.mlpackage")

torch.manual_seed(0)
stem = DiTStem(sd).eval()
x0 = torch.randn(1, 16, 64, 64)
ts = t_sin_vec(0.85)
ctx = torch.randn(1, CTX, 1, TCTX) * 0.5
cos = torch.ones(1, DH // 2, 1, 1024)
sin = torch.zeros(1, DH // 2, 1, 1024)
with torch.no_grad():
    x32, e32, l32 = stem(x0, ts)
    x16, e16, l16 = x32.half(), e32.half(), l32.half()
    mx32, mx16 = 0.0, 0.0
    for i in range(28):
        blk = DiTBlk(sd, i, 256).eval()
        x32 = blk(x32, e32, l32, ctx, cos, sin)
        b16 = blk.half()
        x16 = b16(x16, e16, l16, ctx.half(), cos.half(), sin.half())
        a32 = float(x32.abs().max())
        a16 = float(x16.float().abs().max())
        mx32, mx16 = max(mx32, a32), max(mx16, a16)
        if i % 7 == 0 or i >= 25 or not torch.isfinite(x16).all():
            print(f"blk {i:02d}: f32_max={a32:.1f} f16_max={a16:.1f} f16_fin={bool(torch.isfinite(x16).all())}")
        del blk, b16
    v32 = head(x32, e32, l32)
    v16 = head.half()(x16, e16, l16).float()
    c = F.cosine_similarity(v32.flatten(), v16.flatten(), dim=0).item()
    print(f"MAX residual: f32={mx32:.1f} f16={mx16:.1f} | v32 std={v32.std():.3f} v16 std={v16.std():.3f} cos={c:.5f}")
