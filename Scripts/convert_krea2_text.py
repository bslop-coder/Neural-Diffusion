import argparse, gc, json, os, sys, time
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hf_st import RemoteST, ShardedST

REPO = "unsloth/Krea-2-Turbo"
TENC, TTXT, PREFIX = 674, 640, 34
QD, QH, QKV, QDH = 2560, 32, 8, 128
TD, TH, TDH = 2560, 20, 128
KD = 6144
TAPS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]

def mk_conv(w):
    c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=False)
    c.weight.data.copy_(w.view(w.shape[0], w.shape[1], 1, 1).float())
    return c

def mk_lin(w, b=None):
    c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=b is not None)
    c.weight.data.copy_(w.view(w.shape[0], w.shape[1], 1, 1).float())
    if b is not None: c.bias.data.copy_(b.float())
    return c

class RMS(nn.Module):
    def __init__(self, w, eps, shift=0.0):
        super().__init__()
        self.eps = eps
        self.register_buffer("w", (w.float() + shift).view(1, -1, 1, 1))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + self.eps) * self.w

class QKRM(nn.Module):
    def __init__(self, w, heads, eps, shift=0.0):
        super().__init__()
        self.h = heads; self.eps = eps
        self.register_buffer("w", (w.float() + shift).view(1, 1, QDH, 1))
    def forward(self, x, s):
        xh = x.view(1, self.h, QDH, s)
        return (xh * torch.rsqrt(xh.pow(2).mean(dim=2, keepdim=True) + self.eps) * self.w).view(1, self.h * QDH, 1, s)

def rope_half(x, cos, sin, h):
    s = x.shape[3]
    xh = x.view(1, h, 2, QDH // 2, s); x0, x1 = xh[:, :, 0], xh[:, :, 1]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=2).view(1, h * QDH, 1, s)

class Qwen3Blk(nn.Module):
    def __init__(self, te, i):
        super().__init__()
        p = f"language_model.layers.{i}"
        self.n1 = RMS(te.get(f"{p}.input_layernorm.weight"), 1e-6)
        self.q = mk_conv(te.get(f"{p}.self_attn.q_proj.weight")); self.k = mk_conv(te.get(f"{p}.self_attn.k_proj.weight"))
        self.v = mk_conv(te.get(f"{p}.self_attn.v_proj.weight")); self.o = mk_conv(te.get(f"{p}.self_attn.o_proj.weight"))
        self.qn = QKRM(te.get(f"{p}.self_attn.q_norm.weight"), QH, 1e-6)
        self.kn = QKRM(te.get(f"{p}.self_attn.k_norm.weight"), QKV, 1e-6)
        self.n2 = RMS(te.get(f"{p}.post_attention_layernorm.weight"), 1e-6)
        self.w1 = mk_conv(te.get(f"{p}.mlp.gate_proj.weight")); self.w3 = mk_conv(te.get(f"{p}.mlp.up_proj.weight"))
        self.w2 = mk_conv(te.get(f"{p}.mlp.down_proj.weight")); self.sc = QDH ** -0.5
    def forward(self, x, cos, sin, mask):
        s = x.shape[3]; xn = self.n1(x)
        q = rope_half(self.qn(self.q(xn), s), cos, sin, QH)
        k = rope_half(self.kn(self.k(xn), s), cos, sin, QKV); v = self.v(xn)
        qc = q.view(1, QKV, 4, QDH, s).permute(0, 3, 1, 2, 4)
        kc = k.view(1, QKV, QDH, s).permute(0, 2, 1, 3); vc = v.view(1, QKV, QDH, s).permute(0, 2, 1, 3)
        outs = []
        for r in range(4):
            a = torch.softmax(torch.einsum("bchq,bchk->bkhq", qc[:, :, :, r, :], kc) * self.sc + mask, dim=1)
            outs.append(torch.einsum("bkhq,bchk->bchq", a, vc))
        ao = torch.stack(outs, dim=3).reshape(1, QDH, QH, s).permute(0, 2, 1, 3).reshape(1, QH * QDH, 1, s)
        x = x + self.o(ao); xn2 = self.n2(x)
        return x + self.w2(F.silu(self.w1(xn2)) * self.w3(xn2))

class Qwen3Chunk(nn.Module):
    def __init__(self, te, s0, s1):
        super().__init__()
        self.idxs = list(range(s0, s1)); self.blks = nn.ModuleList([Qwen3Blk(te, i) for i in self.idxs])
    def forward(self, x, cos, sin, mask):
        taps = []
        for i, b in zip(self.idxs, self.blks):
            x = b(x, cos, sin, mask)
            if i in TAPS: taps.append(x)
        return (*taps, x) if self.idxs[-1] < 35 else tuple(taps)

class TFBlk(nn.Module):
    def __init__(self, st, p):
        super().__init__()
        self.n1 = RMS(st.get(f"{p}.norm1.weight"), 1e-5, shift=1.0)
        self.q = mk_conv(st.get(f"{p}.attn.to_q.weight")); self.k = mk_conv(st.get(f"{p}.attn.to_k.weight"))
        self.v = mk_conv(st.get(f"{p}.attn.to_v.weight")); self.g = mk_conv(st.get(f"{p}.attn.to_gate.weight"))
        self.o = mk_conv(st.get(f"{p}.attn.to_out.0.weight"))
        self.qn = QKRM(st.get(f"{p}.attn.norm_q.weight"), TH, 1e-5, shift=1.0)
        self.kn = QKRM(st.get(f"{p}.attn.norm_k.weight"), TH, 1e-5, shift=1.0)
        self.n2 = RMS(st.get(f"{p}.norm2.weight"), 1e-5, shift=1.0)
        self.w1 = mk_conv(st.get(f"{p}.ff.gate.weight")); self.w3 = mk_conv(st.get(f"{p}.ff.up.weight"))
        self.w2 = mk_conv(st.get(f"{p}.ff.down.weight")); self.sc = TDH ** -0.5
    def forward(self, x, mask=None):
        n, _, _, s = x.shape
        xn = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5) * self.n1.w
        q = self.q(xn).view(n, TH, TDH, s); q = q * torch.rsqrt(q.pow(2).mean(dim=2, keepdim=True) + 1e-5) * self.qn.w
        k = self.k(xn).view(n, TH, TDH, s); k = k * torch.rsqrt(k.pow(2).mean(dim=2, keepdim=True) + 1e-5) * self.kn.w
        v = self.v(xn).view(n, TH, TDH, s); gt = torch.sigmoid(self.g(xn))
        sc = torch.matmul(q.permute(0, 1, 3, 2), k.permute(0, 1, 2, 3)) * self.sc
        if mask is not None: sc = sc + mask
        ao = torch.matmul(torch.softmax(sc, dim=-1), v.permute(0, 1, 3, 2)).permute(0, 1, 3, 2).reshape(n, TD, 1, s)
        x = x + self.o(ao * gt); xn2 = x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + 1e-5) * self.n2.w
        return x + self.w2(F.silu(self.w1(xn2)) * self.w3(xn2))

class TextFusionAndProj(nn.Module):
    def __init__(self, st):
        super().__init__()
        self.lw = nn.ModuleList([TFBlk(st, f"text_fusion.layerwise_blocks.{i}") for i in range(2)])
        self.register_buffer("proj", st.get("text_fusion.projector.weight").float().view(1, 1, 1, 12))
        self.rf = nn.ModuleList([TFBlk(st, f"text_fusion.refiner_blocks.{i}") for i in range(2)])
        self.tn = RMS(st.get("txt_in.norm.weight"), 1e-5, shift=1.0)
        self.l1 = mk_lin(st.get("txt_in.linear_1.weight"), st.get("txt_in.linear_1.bias"))
        self.l2 = mk_lin(st.get("txt_in.linear_2.weight"), st.get("txt_in.linear_2.bias"))
    def forward(self, h, mask):
        x = h.permute(3, 1, 2, 0).contiguous()
        for b in self.lw: x = b(x)
        x = (x * self.proj).sum(dim=3, keepdim=True).permute(3, 1, 2, 0).contiguous()
        for b in self.rf: x = b(x, mask)
        return self.l2(F.gelu(self.l1(self.tn(x)), approximate="tanh"))

class Krea2TMod(nn.Module):
    def __init__(self, st):
        super().__init__()
        self.l1 = mk_lin(st.get("time_embed.linear_1.weight"), st.get("time_embed.linear_1.bias"))
        self.l2 = mk_lin(st.get("time_embed.linear_2.weight"), st.get("time_embed.linear_2.bias"))
        self.mp = mk_lin(st.get("time_mod_proj.weight"), st.get("time_mod_proj.bias"))
    def forward(self, t):
        emb = self.l2(F.gelu(self.l1(t), approximate="tanh"))
        m = self.mp(F.gelu(emb, approximate="tanh")).chunk(6, dim=1)
        return 1.0 + m[0], m[1], m[2], 1.0 + m[3], m[4], m[5], emb

class Krea2Stem(nn.Module):
    def __init__(self, st): super().__init__(); self.img = mk_lin(st.get("img_in.weight"), st.get("img_in.bias"))
    def forward(self, p): return self.img(p)

class Krea2Head(nn.Module):
    def __init__(self, st):
        super().__init__(); tbl = st.get("final_layer.scale_shift_table").float()
        self.register_buffer("fs", tbl[0].view(1, KD, 1, 1)); self.register_buffer("fsh", tbl[1].view(1, KD, 1, 1))
        self.n = RMS(st.get("final_layer.norm.weight"), 1e-5, shift=1.0)
        self.lin = mk_lin(st.get("final_layer.linear.weight"), st.get("final_layer.linear.bias"))
    def forward(self, x, emb): return self.lin(self.n(x) * (1.0 + emb + self.fs) + (emb + self.fsh))

def w4_pal(m): return cto.coreml.palettize_weights(m, config=cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpPalettizerConfig(mode="kmeans", nbits=4, granularity="per_grouped_channel", group_size=16, weight_threshold=2097152)}))
def w8_lin(m): return cto.coreml.linear_quantize_weights(m, config=cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=2097152)}))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("aux", "te", "fusion"), required=True); ap.add_argument("--chunk", type=int, default=0); ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(); os.makedirs(args.out_dir, exist_ok=True); t0 = time.time()
    if args.mode == "fusion":
        st = ShardedST(REPO, "transformer")
        with torch.no_grad():
            fm = TextFusionAndProj(st).eval(); tr = torch.jit.trace(fm, (torch.randn(12, TD, 1, TTXT), torch.zeros(1, 1, 1, TTXT)))
            w8_lin(ct.convert(tr, inputs=[ct.TensorType(name="h", shape=(12, TD, 1, TTXT), dtype=np.float16), ct.TensorType(name="mask", shape=(1, 1, 1, TTXT), dtype=np.float16)], outputs=[ct.TensorType(name="txt_ctx", dtype=np.float16)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)).save(os.path.join(args.out_dir, "krea2_text_fusion.mlpackage"))
        json.dump({"family": "krea2", "t_enc": TENC, "t_txt": TTXT, "prefix_len": PREFIX, "taps": TAPS, "rope_theta": 5000000.0, "te_chunks": 6, "base_shift": 0.5, "max_shift": 1.15, "base_seq": 256, "max_seq": 6400}, open(os.path.join(args.out_dir, "krea2_text_meta.json"), "w"))
        print(f"FUSION DONE T={TTXT} in {time.time()-t0:.1f}s", flush=True)
    elif args.mode == "aux":
        te = RemoteST(f"https://huggingface.co/{REPO}/resolve/main/text_encoder/model.safetensors")
        emb = te.get("language_model.embed_tokens.weight", torch.float16).contiguous(); assert emb.shape == (151936, 2560)
        emb.numpy().tofile(os.path.join(args.out_dir, "qwen3vl_embed_tokens.bin")); del emb; gc.collect()
        from huggingface_hub import hf_hub_download
        open(os.path.join(args.out_dir, "qwen3vl_tokenizer.json"), "wb").write(open(hf_hub_download(REPO, "tokenizer/tokenizer.json"), "rb").read())
        st = ShardedST(REPO, "transformer")
        with torch.no_grad():
            sm = Krea2Stem(st).eval(); tr = torch.jit.trace(sm, (torch.randn(1, 64, 1, 4096),))
            ct.convert(tr, inputs=[ct.TensorType(name="patches", shape=(1, 64, 1, 4096), dtype=np.float16)], outputs=[ct.TensorType(name="x", dtype=np.float16)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True).save(os.path.join(args.out_dir, "krea2_stem.mlpackage"))
            del sm, tr; gc.collect()
            hm = Krea2Head(st).eval(); tr = torch.jit.trace(hm, (torch.randn(1, KD, 1, 4096), torch.randn(1, KD, 1, 1)))
            ct.convert(tr, inputs=[ct.TensorType(name="x", shape=(1, KD, 1, 4096), dtype=np.float16), ct.TensorType(name="temb", shape=(1, KD, 1, 1), dtype=np.float16)], outputs=[ct.TensorType(name="patches", dtype=np.float16)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True).save(os.path.join(args.out_dir, "krea2_head.mlpackage"))
            del hm, tr; gc.collect()
            tm = Krea2TMod(st).eval(); tr = torch.jit.trace(tm, (torch.randn(1, 256, 1, 1),))
            w8_lin(ct.convert(tr, inputs=[ct.TensorType(name="t_emb", shape=(1, 256, 1, 1), dtype=np.float16)], outputs=[ct.TensorType(name=n, dtype=np.float16) for n in ("ps", "sh", "pg", "qs", "qsh", "qg", "temb")], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)).save(os.path.join(args.out_dir, "krea2_tmod.mlpackage"))
            del tm, tr; gc.collect()
            fm = TextFusionAndProj(st).eval(); tr = torch.jit.trace(fm, (torch.randn(12, TD, 1, TTXT), torch.zeros(1, 1, 1, TTXT)))
            w8_lin(ct.convert(tr, inputs=[ct.TensorType(name="h", shape=(12, TD, 1, TTXT), dtype=np.float16), ct.TensorType(name="mask", shape=(1, 1, 1, TTXT), dtype=np.float16)], outputs=[ct.TensorType(name="txt_ctx", dtype=np.float16)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)).save(os.path.join(args.out_dir, "krea2_text_fusion.mlpackage"))
            del fm, tr; gc.collect()
        json.dump({"family": "krea2", "t_enc": TENC, "t_txt": TTXT, "prefix_len": PREFIX, "taps": TAPS, "rope_theta": 5000000.0, "te_chunks": 6, "base_shift": 0.5, "max_shift": 1.15, "base_seq": 256, "max_seq": 6400}, open(os.path.join(args.out_dir, "krea2_text_meta.json"), "w"))
        print(f"AUX DONE in {time.time()-t0:.1f}s", flush=True)
    else:
        s0 = args.chunk * 6; s1 = s0 + 6
        te = RemoteST(f"https://huggingface.co/{REPO}/resolve/main/text_encoder/model.safetensors")
        mod = Qwen3Chunk(te, s0, s1).eval()
        xs = (torch.randn(1, QD, 1, TENC), torch.ones(1, 1, QDH // 2, TENC), torch.zeros(1, 1, QDH // 2, TENC), torch.zeros(1, TENC, 1, TENC))
        with torch.no_grad(): tr = torch.jit.trace(mod, xs)
        ins = [ct.TensorType(name="x", shape=(1, QD, 1, TENC), dtype=np.float16), ct.TensorType(name="cos", shape=(1, 1, QDH // 2, TENC), dtype=np.float16), ct.TensorType(name="sin", shape=(1, 1, QDH // 2, TENC), dtype=np.float16), ct.TensorType(name="mask", shape=(1, TENC, 1, TENC), dtype=np.float16)]
        out_names = [f"t{i:02d}" for i in range(s0, s1) if i in TAPS] + (["x_out"] if s1 < 36 else [])
        m = ct.convert(tr, inputs=ins, outputs=[ct.TensorType(name=n, dtype=np.float16) for n in out_names], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
        del mod, tr; gc.collect()
        out_p = os.path.join(args.out_dir, f"qwen3vl_c{args.chunk}.mlpackage")
        w4_pal(m).save(out_p)
        sz = sum(os.path.getsize(os.path.join(r, fn)) for r, _, fs in os.walk(out_p) for fn in fs) / 1048576.0
        print(f"SAVED qwen3vl_c{args.chunk} ({s0}..{s1-1}) outs={out_names} sz={sz:.1f}MB ({time.time()-t0:.1f}s)", flush=True)
