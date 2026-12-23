import argparse, gc, json, math, os, sys, time
import coremltools as ct
import coremltools.optimize as cto
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil.scope import ScopeInfo, ScopeSource
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

D, CTX, H, DH, HID, LORA, TCTX = 2048, 1024, 16, 128, 8192, 256, 512

def ld_conv(w, b=None):
    w = w.float()
    c = nn.Conv2d(w.shape[1], w.shape[0], 1, bias=(b is not None))
    with torch.no_grad():
        c.weight.copy_(w.view(w.shape[0], w.shape[1], 1, 1))
        if b is not None:
            c.bias.copy_(b.float())
    return c

def safe_ln_ch(x, eps=1e-6):
    xc = x - x.mean(dim=1, keepdim=True)
    sl = xc.abs().amax(dim=1, keepdim=True).clamp(min=1e-3)
    xs = xc / sl
    return xs * torch.rsqrt((xs * xs).mean(dim=1, keepdim=True) + eps)

class RMSCh(nn.Module):
    def __init__(self, w, eps=1e-6):
        super().__init__()
        self.register_buffer("w", w.float().view(1, -1, 1, 1))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(dim=1, keepdim=True) + self.eps) * self.w

class RMS4D(nn.Module):
    def __init__(self, w, eps=1e-6):
        super().__init__()
        self.register_buffer("w", w.float().view(1, 1, DH, 1))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(dim=2, keepdim=True) + self.eps) * self.w

def rope4d(x, cos, sin):
    c, s = cos.view(1, 1, DH // 2, -1), sin.view(1, 1, DH // 2, -1)
    x1, x2 = torch.chunk(x, 2, dim=2)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=2)

class SQConv(nn.Module):
    def __init__(self, conv, inv_s):
        super().__init__()
        self.register_buffer("inv_s", inv_s.float().view(1, -1, 1, 1))
        self.conv = conv
    def forward(self, x):
        return self.conv(x * self.inv_s)

class DiTStem(nn.Module):
    def __init__(self, sd, k_res=1.0):
        super().__init__()
        p = "model.diffusion_model"
        self.xproj = ld_conv(sd[f"{p}.x_embedder.proj.1.weight"])
        if k_res != 1.0:
            self.xproj.weight.data.div_(k_res)
        self.t1 = ld_conv(sd[f"{p}.t_embedder.1.linear_1.weight"])
        self.t2 = ld_conv(sd[f"{p}.t_embedder.1.linear_2.weight"])
        self.tn = RMSCh(sd[f"{p}.t_embedding_norm.weight"])
    def forward(self, x_lat, t_sin):
        b, c, h, w = x_lat.shape
        xp = torch.cat([x_lat, torch.zeros(b, 1, h, w, dtype=x_lat.dtype, device=x_lat.device)], dim=1)
        xp = xp.view(b, c + 1, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, (c + 1) * 4, 1, (h // 2) * (w // 2))
        return self.xproj(xp), self.tn(t_sin), self.t2(F.silu(self.t1(t_sin)))

class DiTHead(nn.Module):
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

class DiTBlk(nn.Module):
    def __init__(self, sd, i, qt, k_res=1.0, s1=None, s2=None, qt_ca=None):
        super().__init__()
        p = f"model.diffusion_model.blocks.{i}"
        self.qt = qt
        self.qt_ca = qt_ca if qt_ca is not None else qt
        self.sq, self.sk, self.sv, self.so = [ld_conv(sd[f"{p}.self_attn.{k}.weight"]) for k in ("q_proj", "k_proj", "v_proj", "output_proj")]
        self.cq, self.ck, self.cv, self.co = [ld_conv(sd[f"{p}.cross_attn.{k}.weight"]) for k in ("q_proj", "k_proj", "v_proj", "output_proj")]
        self.sqn, self.skn = RMS4D(sd[f"{p}.self_attn.q_norm.weight"]), RMS4D(sd[f"{p}.self_attn.k_norm.weight"])
        self.cqn, self.ckn = RMS4D(sd[f"{p}.cross_attn.q_norm.weight"]), RMS4D(sd[f"{p}.cross_attn.k_norm.weight"])
        self.fc1, self.fc2 = ld_conv(sd[f"{p}.mlp.layer1.weight"]), ld_conv(sd[f"{p}.mlp.layer2.weight"])
        if k_res != 1.0:
            self.so.weight.data.div_(k_res)
            self.co.weight.data.div_(k_res)
            self.fc2.weight.data.div_(k_res)
        if s1 is not None:
            self.fc1.weight.data.mul_(s1.float().view(1, -1, 1, 1))
            self.register_buffer("inv_s1", (1.0 / s1.float()).view(1, -1, 1, 1))
        else:
            self.inv_s1 = None
        if s2 is not None:
            self.fc2.weight.data.mul_(s2.float().view(1, -1, 1, 1))
            self.fc2 = SQConv(self.fc2, 1.0 / s2.float())
        self.ms1, self.ms2 = ld_conv(sd[f"{p}.adaln_modulation_self_attn.1.weight"]), ld_conv(sd[f"{p}.adaln_modulation_self_attn.2.weight"])
        self.mc1, self.mc2 = ld_conv(sd[f"{p}.adaln_modulation_cross_attn.1.weight"]), ld_conv(sd[f"{p}.adaln_modulation_cross_attn.2.weight"])
        self.mm1, self.mm2 = ld_conv(sd[f"{p}.adaln_modulation_mlp.1.weight"]), ld_conv(sd[f"{p}.adaln_modulation_mlp.2.weight"])
        self.scale = 1.0 / math.sqrt(DH)

    def _mod(self, m1, m2, emb, lora, x, inv_s=None):
        sh, sc, gt = (m2(m1(F.silu(emb))) + lora).chunk(3, dim=1)
        if inv_s is not None:
            return safe_ln_ch(x) * ((1.0 + sc) * inv_s) + sh * inv_s, gt
        return safe_ln_ch(x) * (1.0 + sc) + sh, gt

    def _attn(self, q, k, v, qn, kn, cos, sin):
        s, tc = q.shape[3], k.shape[3]
        q4, k4, v4 = qn(q.view(1, H, DH, s)), kn(k.view(1, H, DH, tc)), v.view(1, H, DH, tc)
        if cos is not None:
            q4, k4 = rope4d(q4, cos, sin), rope4d(k4, cos, sin)
        outs = []
        for qi, ki, vi in zip(torch.split(q4, 1, dim=1), torch.split(k4, 1, dim=1), torch.split(v4, 1, dim=1)):
            qc, kc, vc = qi.view(1, DH, 1, s), ki.view(1, DH, 1, tc), vi.view(1, DH, 1, tc)
            qs = []
            for qti in torch.split(qc, self.qt if cos is not None else self.qt_ca, dim=3):
                a = torch.softmax(torch.einsum("bchq,bchk->bkhq", qti, kc) * self.scale, dim=1)
                qs.append(torch.einsum("bkhq,bchk->bchq", a, vc))
            outs.append(torch.cat(qs, dim=3))
        return torch.cat(outs, dim=1)

    def forward(self, x, emb, lora, ctx, cos, sin, stats=None):
        xn, gt = self._mod(self.ms1, self.ms2, emb, lora, x)
        x = x + gt * self.so(self._attn(self.sq(xn), self.sk(xn), self.sv(xn), self.sqn, self.skn, cos, sin))
        xn, gt = self._mod(self.mc1, self.mc2, emb, lora, x)
        x = x + gt * self.co(self._attn(self.cq(xn), self.ck(ctx), self.cv(ctx), self.cqn, self.ckn, None, None))
        xn, gt = self._mod(self.mm1, self.mm2, emb, lora, x, self.inv_s1)
        h1 = self.fc1(xn)
        a1 = F.gelu(h1)
        h2 = self.fc2(a1)
        if stats is not None:
            stats.append((xn, h1, a1, h2))
        return x + gt * h2

class Chunk(nn.Module):
    def __init__(self, sd, idxs, qt, k_res=1.0, sq_s1=None, sq_s2=None, w8a16_blks=(), qt_ca=None):
        super().__init__()
        sk = set(w8a16_blks)
        self.blks = nn.ModuleList([
            DiTBlk(sd, i, qt, k_res=k_res,
                   s1=(sq_s1[i] if (sq_s1 is not None and i not in sk) else None),
                   s2=(sq_s2[i] if (sq_s2 is not None and i not in sk) else None),
                   qt_ca=qt_ca)
            for i in idxs
        ])
    def forward(self, x, emb, lora, ctx, cos, sin):
        for b in self.blks:
            x = b(x, emb, lora, ctx, cos, sin)
        return x

def t_sin_vec(tval):
    half = D // 2
    exp = -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half
    ang = float(tval) * torch.exp(exp)
    return torch.cat([torch.cos(ang), torch.sin(ang)], dim=0).view(1, D, 1, 1)

def pscale(t, q=0.99995):
    flat = t.detach().float().abs().reshape(-1).contiguous().numpy()
    k = max(1, int(round(flat.size * (1.0 - q))))
    idx = flat.size - k
    qv = float(np.partition(flat, idx)[idx])
    return float(max(qv / 127.0, 1e-4))

def rope1d(T, dim, theta):
    half = dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / dim))
    pos = torch.arange(T, dtype=torch.float32)
    ang = torch.outer(freqs, pos).view(1, half, 1, T)
    return torch.cos(ang), torch.sin(ang)

def calibrate_real(sd, t5_tok_path, chp, cwp, k_res, sq_alpha):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import convert_text as ct_mod
    from tokenizers import Tokenizer

    prompts = [
        "masterpiece, best quality, a cute anime girl with silver hair in a sunlit flower garden, detailed eyes, soft warm lighting",
        "1girl, silver hair, red eyes, fantasy armor, castle ballroom, candlelight, dramatic shadows, vibrant colors, crisp lineart, highly detailed",
    ]
    T = 512
    qtok = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-0.6B", "tokenizer.json"))
    ttok = Tokenizer.from_file(t5_tok_path)
    if not hasattr(qtok, "encode") and hasattr(qtok, "compile"):
        qtok = qtok.compile()
    if not hasattr(ttok, "encode") and hasattr(ttok, "compile"):
        ttok = ttok.compile()

    orig_qf = ct_mod.Qwen3Blk.forward
    orig_af = ct_mod.AdapterAttn.forward
    orig_da = DiTBlk._attn

    def fast_q(self, x, c, s, mask):
        TT = self.T
        h = self.n1(x)
        q4 = ct_mod.rope_half(self.qn(self.q(h).view(1, 16, 128, TT)), c, s)
        k4 = ct_mod.rope_half(self.kn(self.k(h).view(1, 8, 128, TT)), c, s).repeat_interleave(2, dim=1)
        v4 = self.v(h).view(1, 8, 128, TT).repeat_interleave(2, dim=1)
        am = mask.view(1, 1, TT, TT).transpose(2, 3)
        out = F.scaled_dot_product_attention(q4.transpose(2, 3), k4.transpose(2, 3), v4.transpose(2, 3), attn_mask=am)
        x = x + self.o(out.transpose(2, 3).reshape(1, 2048, 1, TT))
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))

    def fast_a(self, x, ctx, c, s, k_mask):
        TT = self.T
        q4 = ct_mod.rope_half(self.qn(self.q(x).view(1, 16, 64, TT)), c, s)
        k4 = ct_mod.rope_half(self.kn(self.k(ctx).view(1, 16, 64, TT)), c, s)
        v4 = self.v(ctx).view(1, 16, 64, TT)
        am = k_mask.view(1, 1, 1, TT)
        out = F.scaled_dot_product_attention(q4.transpose(2, 3), k4.transpose(2, 3), v4.transpose(2, 3), attn_mask=am)
        return self.o(out.transpose(2, 3).reshape(1, 1024, 1, TT))

    def fast_d(self, q, k, v, qn, kn, cos, sin):
        s_, tc_ = q.shape[3], k.shape[3]
        q4 = qn(q.view(1, H, DH, s_))
        k4 = kn(k.view(1, H, DH, tc_))
        v4 = v.view(1, H, DH, tc_)
        if cos is not None:
            q4, k4 = rope4d(q4, cos, sin), rope4d(k4, cos, sin)
        out = F.scaled_dot_product_attention(q4.transpose(2, 3), k4.transpose(2, 3), v4.transpose(2, 3))
        return out.transpose(2, 3).reshape(1, H * DH, 1, s_)

    ct_mod.Qwen3Blk.forward = fast_q
    ct_mod.AdapterAttn.forward = fast_a
    DiTBlk._attn = fast_d

    try:
        qsd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors"), device="cpu")
        qm = ct_mod.Qwen3Enc(qsd, 28, 1e-6, T).eval()
        qemb = qsd["model.embed_tokens.weight"].float()
        del qsd
        qc, qs = rope1d(T, 128, 1_000_000.0)
        q_list = []
        with torch.no_grad():
            for pr in prompts:
                qids = qtok.encode(pr, add_special_tokens=False).ids[:T]
                qlen = max(1, len(qids))
                qids = qids + [151643] * (T - len(qids))
                qx = qemb[torch.tensor(qids)].T.unsqueeze(0).unsqueeze(2)
                mask = torch.full((1, T, 1, T), -10000.0)
                for q in range(T):
                    mask[0, :min(q + 1, qlen), 0, q] = 0.0
                q_list.append((qm(qx, qc, qs, mask), qlen))
        del qm, qemb; gc.collect()

        am = ct_mod.LLMAdapterMod(sd, T, 6).eval()
        temb = sd["model.diffusion_model.llm_adapter.embed.weight"].float()
        tc, ts = rope1d(T, 64, 10_000.0)
        ctxs = []
        with torch.no_grad():
            for pr, (qh, qlen) in zip(prompts, q_list):
                tids = ttok.encode(pr).ids
                if not tids or tids[-1] != 1:
                    tids = tids[:T - 1] + [1]
                tids = tids[:T]
                tlen = max(1, len(tids))
                tids = tids + [0] * (T - len(tids))
                te = temb[torch.tensor(tids)].T.unsqueeze(0).unsqueeze(2)
                sa_m = torch.zeros(1, T, 1, 1); sa_m[:, tlen:, :, :] = -10000.0
                ca_m = torch.zeros(1, T, 1, 1); ca_m[:, qlen:, :, :] = -10000.0
                tv = torch.zeros(1, 1, 1, T); tv[:, :, :, :tlen] = 1.0
                ctxs.append(am(qh, te, tc, ts, sa_m, ca_m, tv))
        del am, temb, q_list; gc.collect()

        cs = chp * cwp
        dh = (DH // 6) * 2
        dt = DH - 2 * dh
        sr = torch.arange(0, dh, 2, dtype=torch.float32)[:dh // 2] / dh
        hf = 1.0 / ((10000.0 * (4.0 ** (dh / (dh - 2)))) ** sr)
        seq = torch.arange(max(chp, cwp), dtype=torch.float32)
        et = torch.zeros(chp, cwp, dt // 2)
        eh = torch.outer(seq[:chp], hf)[:, None, :].expand(chp, cwp, -1)
        ew = torch.outer(seq[:cwp], hf)[None, :, :].expand(chp, cwp, -1)
        ang = torch.cat([et, eh, ew], dim=-1).reshape(cs, DH // 2).T.view(1, DH // 2, 1, cs)
        cos, sin = torch.cos(ang), torch.sin(ang)

        torch.set_num_threads(os.cpu_count() or 4)
        stem = DiTStem(sd, k_res=k_res).eval()
        head = DiTHead(sd, chp, cwp).eval()
        blks = [DiTBlk(sd, i, 256, k_res=k_res).eval() for i in range(28)]

        am_fc1 = [torch.zeros(D) for _ in range(28)]
        am_fc2 = [torch.zeros(HID) for _ in range(28)]
        scales = {}
        res_max = 0.0
        bmax = [0.0] * 28
        steps = 6
        sigmas = [(3.0 * (steps - i) / steps) / (1.0 + 2.0 * (steps - i) / steps) for i in range(steps + 1)]
        cap_steps = {0, 2, 4, 5}
        with torch.no_grad():
            for pi, ctx in enumerate(ctxs):
                torch.manual_seed(42 + pi * 17)
                lat = torch.randn(1, 16, chp * 2, cwp * 2)
                for si in range(steps):
                    t0 = time.time()
                    x, emb, lora = stem(lat, t_sin_vec(sigmas[si]))
                    want = si in cap_steps
                    for bi, b in enumerate(blks):
                        st = [] if want else None
                        x = b(x, emb, lora, ctx, cos, sin, st)
                        xm = float(x.abs().max().item())
                        bmax[bi] = max(bmax[bi], xm)
                        res_max = max(res_max, xm)
                        if want:
                            xn, h1, a1, h2 = st[0]
                            am_fc1[bi] = torch.maximum(am_fc1[bi], xn.abs().amax(dim=(0, 2, 3)))
                            am_fc2[bi] = torch.maximum(am_fc2[bi], a1.abs().amax(dim=(0, 2, 3)))
                            for nm, t in [("fc1_in", xn), ("fc1_out", h1), ("fc2_in", a1), ("fc2_out", h2)]:
                                key = f"{bi}_{nm}"
                                scales[key] = max(scales.get(key, 0.0), pscale(t))
                    v = head(x, emb, lora)
                    lat = lat + (sigmas[si + 1] - sigmas[si]) * v
                    print(f"Calib p{pi} s{si+1}/{steps} sigma={sigmas[si]:.2f} res_max={res_max:.1f} ({time.time()-t0:.1f}s)", flush=True)

        sq_s1, sq_s2 = None, None
        if sq_alpha > 0.0:
            sq_s1, sq_s2 = [], []
            for bi, b in enumerate(blks):
                w1c = b.fc1.weight.data.abs().amax(dim=(0, 2, 3)).clamp(min=1e-5)
                w2c = (b.fc2.weight.data.abs().amax(dim=(0, 2, 3)) * k_res).clamp(min=1e-5)
                s1 = (am_fc1[bi].clamp(min=1e-5).pow(sq_alpha) / w1c.pow(1.0 - sq_alpha)).clamp(0.05, 20.0)
                s2 = (am_fc2[bi].clamp(min=1e-5).pow(sq_alpha) / w2c.pow(1.0 - sq_alpha)).clamp(0.05, 20.0)
                sq_s1.append(s1)
                sq_s2.append(s2)
                scales[f"{bi}_fc1_in"] = 0.0
                scales[f"{bi}_fc2_in"] = 0.0
            with torch.no_grad():
                for pi, ctx in enumerate(ctxs):
                    torch.manual_seed(42 + pi * 17)
                    lat = torch.randn(1, 16, chp * 2, cwp * 2)
                    for si in range(steps):
                        x, emb, lora = stem(lat, t_sin_vec(sigmas[si]))
                        want = si in cap_steps
                        for bi, b in enumerate(blks):
                            st = [] if want else None
                            x = b(x, emb, lora, ctx, cos, sin, st)
                            if want:
                                xn, _, a1, _ = st[0]
                                scales[f"{bi}_fc1_in"] = max(scales[f"{bi}_fc1_in"], pscale(xn / sq_s1[bi].view(1, -1, 1, 1)))
                                scales[f"{bi}_fc2_in"] = max(scales[f"{bi}_fc2_in"], pscale(a1 / sq_s2[bi].view(1, -1, 1, 1)))
                        if si < steps - 1:
                            v = head(x, emb, lora)
                            lat = lat + (sigmas[si + 1] - sigmas[si]) * v
            print("SQ s1 med/max:", round(float(torch.cat(sq_s1).median()), 3), round(float(torch.cat(sq_s1).max()), 3),
                  "s2 med/max:", round(float(torch.cat(sq_s2).median()), 3), round(float(torch.cat(sq_s2).max()), 3), flush=True)
        tail = {i: (round(bmax[i], 1), round(scales[f"{i}_fc2_out"] * 127.0, 1)) for i in range(24, 28)}
        print("Tail res_max/fc2_out:", tail, flush=True)
        print(f"Calib DONE k_res={k_res} sq_alpha={sq_alpha} MAX_RES={res_max:.1f} blk27_fc2_out={scales['27_fc2_out']*127.0:.1f}", flush=True)
        del stem, head, blks, ctxs
        gc.collect()
        return scales, sq_s1, sq_s2
    finally:
        ct_mod.Qwen3Blk.forward = orig_qf
        ct_mod.AdapterAttn.forward = orig_af
        DiTBlk._attn = orig_da

def export_chunk(sd, idxs, scales, out_dir, s, qt, k_res, sq_s1, sq_s2, w8a16_blks=(), qt_ca=None):
    t0 = time.time()
    sk = set(w8a16_blks)
    mod = Chunk(sd, idxs, qt, k_res=k_res, sq_s1=sq_s1, sq_s2=sq_s2, w8a16_blks=sk, qt_ca=qt_ca).eval()
    with torch.no_grad():
        tr = torch.jit.trace(mod, (torch.randn(1, D, 1, s), torch.randn(1, D, 1, 1), torch.randn(1, 3 * D, 1, 1), torch.randn(1, CTX, 1, TCTX), torch.ones(1, DH // 2, 1, s), torch.zeros(1, DH // 2, 1, s)))
    ins = [
        ct.TensorType(name="x", shape=(1, D, 1, s), dtype=np.float16),
        ct.TensorType(name="emb", shape=(1, D, 1, 1), dtype=np.float16),
        ct.TensorType(name="lora", shape=(1, 3 * D, 1, 1), dtype=np.float16),
        ct.TensorType(name="ctx", shape=(1, CTX, 1, TCTX), dtype=np.float16),
        ct.TensorType(name="cos", shape=(1, DH // 2, 1, s), dtype=np.float16),
        ct.TensorType(name="sin", shape=(1, DH // 2, 1, s), dtype=np.float16),
    ]
    prog = ct.convert(tr, inputs=ins, outputs=[ct.TensorType(name="y", dtype=np.float16)], convert_to="milinternal", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16)
    blk = prog.functions["main"]
    cops = [op for op in blk.operations if op.op_type == "conv" and max(op.inputs["weight"].val.shape[:2]) >= HID]
    assert len(cops) == 2 * len(idxs), f"expected {2*len(idxs)} mlp convs got {len(cops)}"
    with blk:
        for k, op in enumerate(cops):
            bidx = idxs[k // 2]
            if bidx in sk:
                continue
            kind = "fc1" if (k % 2 == 0) else "fc2"
            sin_v, sout_v = scales[f"{bidx}_{kind}_in"], scales[f"{bidx}_{kind}_out"]
            sc = [ScopeInfo(source=a, data=b) for a, b in op.scopes.items() if a != ScopeSource.COREMLTOOLS_GRAPH_PASS]
            with mb.scope(*sc):
                zp = mb.const(val=np.int8(0), before_op=op)
                si = mb.const(val=np.float16(sin_v), before_op=op)
                so = mb.const(val=np.float16(sout_v), before_op=op)
                dqx = mb.dequantize(input=mb.quantize(input=op.x, scale=si, zero_point=zp, output_dtype="int8", before_op=op), scale=si, zero_point=zp, before_op=op)
                kw = {a: b for a, b in op.inputs.items() if b is not None}
                kw["x"] = dqx
                dqy = mb.dequantize(input=mb.quantize(input=mb.conv(**kw, before_op=op), scale=so, zero_point=zp, output_dtype="int8", before_op=op), scale=so, zero_point=zp, before_op=op)
            blk.replace_uses_of_var_after_op(anchor_op=op, old_var=op.outputs[0], new_var=dqy, force_replace=True)
            blk.remove_ops([op])
    wcfg = cto.coreml.OptimizationConfig(global_config=None, op_type_configs={"conv": cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", granularity="per_channel", weight_threshold=2097152)})
    m = ct.convert(prog, source="milinternal", convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    nm = f"dit_b{idxs[0]:02d}_{idxs[-1]:02d}.mlpackage"
    cto.coreml.linear_quantize_weights(m, config=wcfg).save(os.path.join(out_dir, nm))
    print("Saved:", nm, f"({time.time() - t0:.1f}s)", flush=True)
    del mod, tr, prog, m
    gc.collect()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=512)
    ap.add_argument("--w", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--qt", type=int, default=256)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--calib-h", type=int, default=512)
    ap.add_argument("--calib-w", type=int, default=512)
    ap.add_argument("--k-res", type=float, default=16.0)
    ap.add_argument("--sq-alpha", type=float, default=0.0)
    ap.add_argument("--w8a16-blks", default="27")
    ap.add_argument("--t5-tok", default="")
    ap.add_argument("--mode", choices=("all", "meta", "chunks"), default="all")
    ap.add_argument("--meta-in", default="")
    ap.add_argument("--sq-in", default="")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=28)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    hp, wp = args.h // 16, args.w // 16
    s = hp * wp
    sd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors"), device="cpu")
    if args.mode in ("all", "meta"):
        assert args.t5_tok, "--t5-tok required for real calibration"
        scales, sq_s1, sq_s2 = calibrate_real(sd, args.t5_tok, args.calib_h // 16, args.calib_w // 16, args.k_res, args.sq_alpha)
        vals = list(scales.values())
        print("Calib scales min/med/max:", round(min(vals), 5), round(float(np.median(vals)), 5), round(max(vals), 5), flush=True)
        w8a16_blks = sorted({int(x) for x in args.w8a16_blks.split(",") if x.strip()})
        json.dump({"h": args.h, "w": args.w, "s": s, "chunk": args.chunk, "qt": args.qt, "k_res": args.k_res, "sq_alpha": args.sq_alpha, "w8a16_blks": w8a16_blks, "scales": scales}, open(os.path.join(args.out_dir, "dit_meta.json"), "w"))
        if sq_s1 is not None:
            torch.save({"s1": sq_s1, "s2": sq_s2}, os.path.join(args.out_dir, "dit_sq.pt"))
        stem = DiTStem(sd, k_res=args.k_res).eval()
        head = DiTHead(sd, hp, wp).eval()
        with torch.no_grad():
            str_ = torch.jit.trace(stem, (torch.randn(1, 16, args.h // 8, args.w // 8), torch.randn(1, D, 1, 1)))
            htr = torch.jit.trace(head, (torch.randn(1, D, 1, s), torch.randn(1, D, 1, 1), torch.randn(1, 3 * D, 1, 1)))
            ct.convert(str_, inputs=[ct.TensorType(name="x_lat", shape=(1, 16, args.h // 8, args.w // 8), dtype=np.float16), ct.TensorType(name="t_sin", shape=(1, D, 1, 1), dtype=np.float16)], outputs=[ct.TensorType(name="x", dtype=np.float16), ct.TensorType(name="emb", dtype=np.float16), ct.TensorType(name="lora", dtype=np.float16)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True).save(os.path.join(args.out_dir, "dit_stem.mlpackage"))
            ct.convert(htr, inputs=[ct.TensorType(name="x", shape=(1, D, 1, s), dtype=np.float16), ct.TensorType(name="emb", shape=(1, D, 1, 1), dtype=np.float16), ct.TensorType(name="lora", shape=(1, 3 * D, 1, 1), dtype=np.float16)], outputs=[ct.TensorType(name="v_pred", dtype=np.float16)], convert_to="mlprogram", minimum_deployment_target=ct.target.iOS26, compute_precision=ct.precision.FLOAT16, skip_model_load=True).save(os.path.join(args.out_dir, "dit_head.mlpackage"))
        del stem, head, str_, htr
        gc.collect()
        k_res, sq_alpha = args.k_res, args.sq_alpha
    else:
        assert args.meta_in, "--meta-in required for --mode chunks"
        meta = json.load(open(args.meta_in))
        scales = meta["scales"]
        k_res = float(meta.get("k_res", 1.0))
        sq_alpha = float(meta.get("sq_alpha", 0.0))
        w8a16_blks = [int(x) for x in meta.get("w8a16_blks", [])]
        sq_s1, sq_s2 = None, None
        if sq_alpha > 0.0:
            assert args.sq_in, "--sq-in required when sq_alpha > 0"
            sqd = torch.load(args.sq_in, map_location="cpu", weights_only=True)
            sq_s1, sq_s2 = sqd["s1"], sqd["s2"]
    if args.mode in ("all", "chunks"):
        end_b = min(28, args.end)
        for start in range(args.start, end_b, args.chunk):
            export_chunk(sd, list(range(start, min(end_b, start + args.chunk))), scales, args.out_dir, s, args.qt, k_res, sq_s1, sq_s2, w8a16_blks)
    print("Exported:", sorted(os.listdir(args.out_dir)), flush=True)
