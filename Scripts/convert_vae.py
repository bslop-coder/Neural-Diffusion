import argparse, math, os, re
import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

MEAN = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
STD = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160]

def t2d(t):
    return t[:, :, -1, :, :].float() if t.ndim == 5 else t.float()

class RMSCh(nn.Module):
    def __init__(self, c, gamma):
        super().__init__()
        self.register_buffer("g", gamma.float().reshape(1, c, 1, 1))
    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(dim=1, keepdim=True) + 1e-6) * self.g

class Res2D(nn.Module):
    def __init__(self, sd, pfx):
        super().__init__()
        g0, w2, b2 = sd[f"{pfx}.residual.0.gamma"], t2d(sd[f"{pfx}.residual.2.weight"]), sd[f"{pfx}.residual.2.bias"].float()
        g3, w6, b6 = sd[f"{pfx}.residual.3.gamma"], t2d(sd[f"{pfx}.residual.6.weight"]), sd[f"{pfx}.residual.6.bias"].float()
        ic, oc = w2.shape[1], w6.shape[0]
        self.n0, self.n3 = RMSCh(ic, g0), RMSCh(w2.shape[0], g3)
        self.c2 = nn.Conv2d(ic, w2.shape[0], 3, padding=1)
        self.c6 = nn.Conv2d(w2.shape[0], oc, 3, padding=1)
        with torch.no_grad():
            self.c2.weight.copy_(w2); self.c2.bias.copy_(b2)
            self.c6.weight.copy_(w6); self.c6.bias.copy_(b6)
        sk = f"{pfx}.shortcut.weight"
        if sk in sd:
            ws = t2d(sd[sk])
            self.sc = nn.Conv2d(ws.shape[1], ws.shape[0], 1)
            with torch.no_grad():
                self.sc.weight.copy_(ws); self.sc.bias.copy_(sd[f"{pfx}.shortcut.bias"].float())
        else:
            self.sc = nn.Identity()
    def forward(self, x):
        h = self.c2(F.silu(self.n0(x)))
        h = self.c6(F.silu(self.n3(h)))
        return h + self.sc(x)

class MidAttn2D(nn.Module):
    def __init__(self, sd, pfx):
        super().__init__()
        wq, bq = sd[f"{pfx}.to_qkv.weight"].float(), sd[f"{pfx}.to_qkv.bias"].float()
        wp, bp = sd[f"{pfx}.proj.weight"].float(), sd[f"{pfx}.proj.bias"].float()
        self.c = wp.shape[0]
        self.norm = RMSCh(self.c, sd[f"{pfx}.norm.gamma"])
        self.qkv = nn.Conv2d(self.c, self.c * 3, 1)
        self.proj = nn.Conv2d(self.c, self.c, 1)
        with torch.no_grad():
            self.qkv.weight.copy_(wq); self.qkv.bias.copy_(bq)
            self.proj.weight.copy_(wp); self.proj.bias.copy_(bp)
        self.scale = 1.0 / math.sqrt(self.c)
    def forward(self, x):
        b, c, h, w = x.shape
        s = h * w
        q, k, v = self.qkv(self.norm(x)).view(b, 3 * c, 1, s).chunk(3, dim=1)
        outs = []
        for qi in torch.split(q, 128, dim=3):
            a = torch.softmax(torch.einsum("bchq,bchk->bkhq", qi, k) * self.scale, dim=1)
            outs.append(torch.einsum("bkhq,bchk->bchq", a, v))
        return x + self.proj(torch.cat(outs, dim=3).view(b, c, h, w))

class Upsample2D(nn.Module):
    def __init__(self, sd, pfx):
        super().__init__()
        w = sd[f"{pfx}.resample.1.weight"].float()
        b = sd[f"{pfx}.resample.1.bias"].float()
        self.conv = nn.Conv2d(w.shape[1], w.shape[0], 3, padding=1)
        with torch.no_grad():
            self.conv.weight.copy_(w); self.conv.bias.copy_(b)
    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))

class WanDec2D(nn.Module):
    def __init__(self, sd):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN, dtype=torch.float32).view(1, 16, 1, 1))
        self.register_buffer("std", torch.tensor(STD, dtype=torch.float32).view(1, 16, 1, 1))
        wc2, bc2 = t2d(sd["conv2.weight"]), sd["conv2.bias"].float()
        self.conv2 = nn.Conv2d(16, 16, 1)
        wc1, bc1 = t2d(sd["decoder.conv1.weight"]), sd["decoder.conv1.bias"].float()
        self.conv1 = nn.Conv2d(16, wc1.shape[0], 3, padding=1)
        with torch.no_grad():
            self.conv2.weight.copy_(wc2); self.conv2.bias.copy_(bc2)
            self.conv1.weight.copy_(wc1); self.conv1.bias.copy_(bc1)
        self.mid0 = Res2D(sd, "decoder.middle.0")
        self.mid1 = MidAttn2D(sd, "decoder.middle.1")
        self.mid2 = Res2D(sd, "decoder.middle.2")
        idxs = sorted({int(m.group(1)) for k in sd if (m := re.match(r"decoder\.upsamples\.(\d+)\.", k))})
        ups = []
        for i in idxs:
            pfx = f"decoder.upsamples.{i}"
            if f"{pfx}.residual.0.gamma" in sd:
                ups.append(Res2D(sd, pfx))
            elif f"{pfx}.resample.1.weight" in sd:
                ups.append(Upsample2D(sd, pfx))
        self.ups = nn.ModuleList(ups)
        wh, bh = t2d(sd["decoder.head.2.weight"]), sd["decoder.head.2.bias"].float()
        self.hn = RMSCh(wh.shape[1], sd["decoder.head.0.gamma"])
        self.hc = nn.Conv2d(wh.shape[1], 3, 3, padding=1)
        with torch.no_grad():
            self.hc.weight.copy_(wh); self.hc.bias.copy_(bh)
        print("Built WanDec2D upsamples:", len(self.ups), "head_in:", wh.shape[1])

    def forward(self, z):
        x = self.conv1(self.conv2(z * self.std + self.mean))
        x = self.mid2(self.mid1(self.mid0(x)))
        for u in self.ups:
            x = u(x)
        return torch.clamp(self.hc(F.silu(self.hn(x))), -1.0, 1.0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    p = hf_hub_download("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors")
    sd = load_file(p, device="cpu")
    dec = WanDec2D(sd).eval()
    dec_keys = [k for k in sd if (k.startswith("decoder.") or k.startswith("conv2.")) and "time_conv" not in k]
    print("Decoder/conv2 non-temporal keys:", len(dec_keys))
    torch.manual_seed(0)
    z = torch.randn(1, 16, 64, 64)
    with torch.no_grad():
        ref = dec(z)
        tr = torch.jit.trace(dec, z)
    print("Ref out:", tuple(ref.shape), "min/max/mean:", float(ref.min()), float(ref.max()), float(ref.mean()))
    ml = ct.convert(tr, inputs=[ct.TensorType(name="z", shape=(1, 16, 64, 64), dtype=np.float16)], outputs=[ct.TensorType(name="rgb", dtype=np.float16)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    out = os.path.join(args.out_dir, "vae_dec_512.mlpackage")
    ml.save(out)
    print("Saved:", out)
