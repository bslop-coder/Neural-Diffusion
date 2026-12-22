import argparse, gc, json, math, os
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

PAD_CTX = 512

def load_conv(w, b=None):
    w = w.float()
    c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=(b is not None))
    with torch.no_grad():
        c.weight.copy_(w.view(w.shape[0], w.shape[1], 1, 1))
        if b is not None:
            c.bias.copy_(b.float())
    return c

class RMSCh(nn.Module):
    def __init__(self, w, eps=1e-6):
        super().__init__()
        self.register_buffer("w", w.float().view(1, -1, 1, 1))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(dim=1, keepdim=True) + self.eps) * self.w

class RMSHead(nn.Module):
    def __init__(self, w, eps=1e-6):
        super().__init__()
        self.register_buffer("w", w.float().view(1, 1, -1, 1))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(dim=2, keepdim=True) + self.eps) * self.w

def rope_half(x, c, s):
    x1, x2 = torch.chunk(x, 2, dim=2)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=2)

class Qwen3Blk(nn.Module):
    def __init__(self, sd, pfx, eps, seq_len):
        super().__init__()
        self.T = seq_len
        self.n1 = RMSCh(sd[f"{pfx}.input_layernorm.weight"], eps)
        self.n2 = RMSCh(sd[f"{pfx}.post_attention_layernorm.weight"], eps)
        self.q = load_conv(sd[f"{pfx}.self_attn.q_proj.weight"])
        self.k = load_conv(sd[f"{pfx}.self_attn.k_proj.weight"])
        self.v = load_conv(sd[f"{pfx}.self_attn.v_proj.weight"])
        self.o = load_conv(sd[f"{pfx}.self_attn.o_proj.weight"])
        self.qn = RMSHead(sd[f"{pfx}.self_attn.q_norm.weight"], eps)
        self.kn = RMSHead(sd[f"{pfx}.self_attn.k_norm.weight"], eps)
        self.gate = load_conv(sd[f"{pfx}.mlp.gate_proj.weight"])
        self.up = load_conv(sd[f"{pfx}.mlp.up_proj.weight"])
        self.down = load_conv(sd[f"{pfx}.mlp.down_proj.weight"])
        self.scale = 1.0 / math.sqrt(128.0)

    def forward(self, x, c, s, mask):
        T = self.T
        h = self.n1(x)
        qh = torch.split(self.qn(self.q(h).view(1, 16, 128, T)), 1, dim=1)
        kh = torch.split(self.kn(self.k(h).view(1, 8, 128, T)), 1, dim=1)
        vh = torch.split(self.v(h).view(1, 8, 128, T), 1, dim=1)
        outs = []
        for i in range(16):
            qi = rope_half(qh[i], c, s).view(1, 128, 1, T)
            ki = rope_half(kh[i // 2], c, s).view(1, 128, 1, T)
            vi = vh[i // 2].view(1, 128, 1, T)
            a = torch.softmax(torch.einsum("bchq,bchk->bkhq", qi, ki) * self.scale + mask, dim=1)
            outs.append(torch.einsum("bkhq,bchk->bchq", a, vi))
        x = x + self.o(torch.cat(outs, dim=1))
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))

class Qwen3Enc(nn.Module):
    def __init__(self, sd, nl, eps, seq_len):
        super().__init__()
        self.T = seq_len
        self.blks = nn.ModuleList([Qwen3Blk(sd, f"model.layers.{i}", eps, seq_len) for i in range(nl)])
        self.norm = RMSCh(sd["model.norm.weight"], eps)
    def forward(self, x, cos, sin, mask):
        c, s = cos.view(1, 1, 64, self.T), sin.view(1, 1, 64, self.T)
        for b in self.blks:
            x = b(x, c, s, mask)
        return self.norm(x)

class AdapterAttn(nn.Module):
    def __init__(self, sd, pfx, seq_len):
        super().__init__()
        self.T = seq_len
        self.q = load_conv(sd[f"{pfx}.q_proj.weight"])
        self.k = load_conv(sd[f"{pfx}.k_proj.weight"])
        self.v = load_conv(sd[f"{pfx}.v_proj.weight"])
        self.o = load_conv(sd[f"{pfx}.o_proj.weight"])
        self.qn = RMSHead(sd[f"{pfx}.q_norm.weight"], 1e-6)
        self.kn = RMSHead(sd[f"{pfx}.k_norm.weight"], 1e-6)
        self.scale = 1.0 / math.sqrt(64.0)
    def forward(self, x, ctx, c, s, k_mask):
        T = self.T
        qh = torch.split(self.qn(self.q(x).view(1, 16, 64, T)), 1, dim=1)
        kh = torch.split(self.kn(self.k(ctx).view(1, 16, 64, T)), 1, dim=1)
        vh = torch.split(self.v(ctx).view(1, 16, 64, T), 1, dim=1)
        outs = []
        for i in range(16):
            qi = rope_half(qh[i], c, s).view(1, 64, 1, T)
            ki = rope_half(kh[i], c, s).view(1, 64, 1, T)
            vi = vh[i].view(1, 64, 1, T)
            a = torch.softmax(torch.einsum("bchq,bchk->bkhq", qi, ki) * self.scale + k_mask, dim=1)
            outs.append(torch.einsum("bkhq,bchk->bchq", a, vi))
        return self.o(torch.cat(outs, dim=1))

class AdapterBlk(nn.Module):
    def __init__(self, sd, pfx, seq_len):
        super().__init__()
        self.ns = RMSCh(sd[f"{pfx}.norm_self_attn.weight"], 1e-6)
        self.sa = AdapterAttn(sd, f"{pfx}.self_attn", seq_len)
        self.nc = RMSCh(sd[f"{pfx}.norm_cross_attn.weight"], 1e-6)
        self.ca = AdapterAttn(sd, f"{pfx}.cross_attn", seq_len)
        self.nm = RMSCh(sd[f"{pfx}.norm_mlp.weight"], 1e-6)
        self.m0 = load_conv(sd[f"{pfx}.mlp.0.weight"], sd[f"{pfx}.mlp.0.bias"])
        self.m2 = load_conv(sd[f"{pfx}.mlp.2.weight"], sd[f"{pfx}.mlp.2.bias"])
    def forward(self, x, ctx, c, s, sa_mask, ca_mask):
        h = self.ns(x)
        x = x + self.sa(h, h, c, s, sa_mask)
        x = x + self.ca(self.nc(x), ctx, c, s, ca_mask)
        return x + self.m2(F.gelu(self.m0(self.nm(x))))

class LLMAdapterMod(nn.Module):
    def __init__(self, sd, seq_len, nb=6):
        super().__init__()
        self.T = seq_len
        p = "model.diffusion_model.llm_adapter"
        self.blks = nn.ModuleList([AdapterBlk(sd, f"{p}.blocks.{i}", seq_len) for i in range(nb)])
        self.op = load_conv(sd[f"{p}.out_proj.weight"], sd[f"{p}.out_proj.bias"])
        self.norm = RMSCh(sd[f"{p}.norm.weight"], 1e-6)
    def forward(self, qwen_h, t5_emb, cos, sin, sa_mask, ca_mask, t_valid):
        c, s = cos.view(1, 1, 32, self.T), sin.view(1, 1, 32, self.T)
        x = t5_emb
        for b in self.blks:
            x = b(x, qwen_h, c, s, sa_mask, ca_mask)
        y = self.norm(self.op(x)) * t_valid
        return F.pad(y, (0, PAD_CTX - self.T)) if self.T < PAD_CTX else y

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--mode", choices=("all", "adapter"), default="all")
    args = ap.parse_args()
    T = args.seq_len
    assert 1 <= T <= PAD_CTX, f"seq_len must be 1..{PAD_CTX}, got {T}"
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = json.load(open(hf_hub_download("Qwen/Qwen3-0.6B", "config.json")))
    eps, theta, nl = float(cfg.get("rms_norm_eps", 1e-6)), float(cfg.get("rope_theta", 1000000.0)), int(cfg["num_hidden_layers"])
    print("Qwen3 cfg:", nl, eps, theta, "seq_len:", T, "mode:", args.mode, flush=True)
    json.dump(
        {"num_layers": nl, "rms_norm_eps": eps, "rope_theta": theta, "seq_len": T, "pad_ctx": PAD_CTX, "adapter_masked": True},
        open(os.path.join(args.out_dir, "text_meta.json"), "w"),
    )
    if args.mode == "all":
        qsd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors"), device="cpu")
        qsd["model.embed_tokens.weight"].to(torch.float16).contiguous().numpy().tofile(os.path.join(args.out_dir, "qwen3_embed_tokens.bin"))
        qm = Qwen3Enc(qsd, nl, eps, T).eval()
        del qsd; gc.collect()
        with torch.no_grad():
            qtr = torch.jit.trace(qm, (torch.randn(1, 1024, 1, T), torch.ones(1, 64, 1, T), torch.zeros(1, 64, 1, T), torch.zeros(1, T, 1, T)))
        qins = [
            ct.TensorType(name="x", shape=(1, 1024, 1, T), dtype=np.float16),
            ct.TensorType(name="cos", shape=(1, 64, 1, T), dtype=np.float16),
            ct.TensorType(name="sin", shape=(1, 64, 1, T), dtype=np.float16),
            ct.TensorType(name="mask", shape=(1, T, 1, T), dtype=np.float16),
        ]
        qml = ct.convert(qtr, inputs=qins, outputs=[ct.TensorType(name="hidden", dtype=np.float16)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
        wcfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", granularity="per_channel")})
        cto.coreml.linear_quantize_weights(qml, config=wcfg).save(os.path.join(args.out_dir, "qwen3_06b_w8a16.mlpackage"))
        print("Saved qwen3_06b_w8a16.mlpackage", flush=True)
        del qm, qtr, qml; gc.collect()

    dsd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors"), device="cpu")
    if args.mode == "all":
        dsd["model.diffusion_model.llm_adapter.embed.weight"].to(torch.float16).contiguous().numpy().tofile(os.path.join(args.out_dir, "t5_embed_tokens.bin"))
    am = LLMAdapterMod(dsd, T, 6).eval()
    del dsd; gc.collect()

    # Self-test: verify padding invariance and exact zero tail in FP32 (<0.5s on CPU)
    torch.manual_seed(0)
    ql, tl = min(13, T), min(17, T)
    qh = torch.randn(1, 1024, 1, T)
    te = torch.randn(1, 1024, 1, T)
    c0, s0 = torch.ones(1, 32, 1, T), torch.zeros(1, 32, 1, T)
    sa_m = torch.zeros(1, T, 1, 1); sa_m[:, tl:, :, :] = -10000.0
    ca_m = torch.zeros(1, T, 1, 1); ca_m[:, ql:, :, :] = -10000.0
    tv = torch.zeros(1, 1, 1, T); tv[:, :, :, :tl] = 1.0
    qh2, te2 = qh.clone(), te.clone()
    if ql < T: qh2[:, :, :, ql:] = torch.randn_like(qh2[:, :, :, ql:]) * 1000.0
    if tl < T: te2[:, :, :, tl:] = torch.randn_like(te2[:, :, :, tl:]) * 1000.0
    with torch.no_grad():
        y1 = am(qh, te, c0, s0, sa_m, ca_m, tv)
        y2 = am(qh2, te2, c0, s0, sa_m, ca_m, tv)
        dv = (y1[:, :, :, :tl] - y2[:, :, :, :tl]).abs().max().item()
        pm = y1[:, :, :, tl:].abs().max().item() if tl < PAD_CTX else 0.0
        print(f"Adapter mask check: valid_diff={dv:.2e} pad_max={pm:.2e} out_max={y1.abs().max().item():.2f}", flush=True)
        assert dv < 1e-4 and pm == 0.0, f"Mask invariance failed: dv={dv} pm={pm}"
        atr = torch.jit.trace(am, (qh, te, c0, s0, sa_m, ca_m, tv))
    ains = [
        ct.TensorType(name="qwen_h", shape=(1, 1024, 1, T), dtype=np.float16),
        ct.TensorType(name="t5_emb", shape=(1, 1024, 1, T), dtype=np.float16),
        ct.TensorType(name="cos", shape=(1, 32, 1, T), dtype=np.float16),
        ct.TensorType(name="sin", shape=(1, 32, 1, T), dtype=np.float16),
        ct.TensorType(name="sa_mask", shape=(1, T, 1, 1), dtype=np.float16),
        ct.TensorType(name="ca_mask", shape=(1, T, 1, 1), dtype=np.float16),
        ct.TensorType(name="t_valid", shape=(1, 1, 1, T), dtype=np.float16),
    ]
    aml = ct.convert(atr, inputs=ains, outputs=[ct.TensorType(name="ctx", dtype=np.float16)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    aml.save(os.path.join(args.out_dir, "llm_adapter.mlpackage"))
    print("Exported:", sorted(os.listdir(args.out_dir)), flush=True)
