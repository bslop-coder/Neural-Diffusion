import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_ln(x, eps=1e-6, fp16_ln=False):
    if not fp16_ln:
        return F.layer_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype)
    xh = x.half().float()
    xc = (xh - xh.mean(dim=-1, keepdim=True).half().float()).half().float()
    sl = xc.abs().amax(dim=-1, keepdim=True).clamp(min=1e-3).half().float()
    xs = (xc / sl).half().float()
    vr = (xs * xs).half().float().mean(dim=-1, keepdim=True).half().float()
    return (xs * torch.rsqrt((vr + eps).half().float()).half().float()).half().float()


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        f = x.float()
        return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rope_3d_cos_sin(t_sz, h_sz, w_sz, head_dim=128, device="cpu"):
    dh = head_dim // 6 * 2
    dt = head_dim - 2 * dh
    sr = torch.arange(0, dh, 2, dtype=torch.float32, device=device)[: dh // 2] / dh
    tr = torch.arange(0, dt, 2, dtype=torch.float32, device=device)[: dt // 2] / dt
    hf = 1.0 / ((10000.0 * (4.0 ** (dh / (dh - 2)))) ** sr)
    wf = 1.0 / ((10000.0 * (4.0 ** (dh / (dh - 2)))) ** sr)
    tf = 1.0 / (10000.0 ** tr)
    seq = torch.arange(max(t_sz, h_sz, w_sz), dtype=torch.float32, device=device)
    et = torch.outer(seq[:t_sz], tf)[:, None, None, :].expand(t_sz, h_sz, w_sz, -1)
    eh = torch.outer(seq[:h_sz], hf)[None, :, None, :].expand(t_sz, h_sz, w_sz, -1)
    ew = torch.outer(seq[:w_sz], wf)[None, None, :, :].expand(t_sz, h_sz, w_sz, -1)
    ang = torch.cat([et, eh, ew], dim=-1).reshape(1, 1, t_sz * h_sz * w_sz, head_dim // 2)
    return torch.cos(ang), torch.sin(ang)


def apply_rope_split_half(x, cos, sin):
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class DiTAttention(nn.Module):
    def __init__(self, q_dim, ctx_dim, n_heads=16, head_dim=128):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, head_dim
        self.is_self = ctx_dim is None
        cdim = q_dim if self.is_self else ctx_dim
        self.q_proj = nn.Linear(q_dim, q_dim, bias=False)
        self.k_proj = nn.Linear(cdim, q_dim, bias=False)
        self.v_proj = nn.Linear(cdim, q_dim, bias=False)
        self.output_proj = nn.Linear(q_dim, q_dim, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

    def forward(self, x, ctx=None, cos=None, sin=None):
        c = x if ctx is None else ctx
        b, s, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, s, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(c).view(b, c.shape[1], self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(c).view(b, c.shape[1], self.n_heads, self.head_dim).transpose(1, 2)
        if self.is_self and cos is not None:
            q = apply_rope_split_half(q, cos, sin)
            k = apply_rope_split_half(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, -1)
        return self.output_proj(out)


class DiTMLP(nn.Module):
    def __init__(self, dim=2048, hid=8192):
        super().__init__()
        self.layer1 = nn.Linear(dim, hid, bias=False)
        self.layer2 = nn.Linear(hid, dim, bias=False)

    def forward(self, x):
        return self.layer2(F.gelu(self.layer1(x)))


class DiTBlock(nn.Module):
    def __init__(self, dim=2048, ctx_dim=1024, heads=16, lora_dim=256):
        super().__init__()
        self.self_attn = DiTAttention(dim, None, heads, dim // heads)
        self.cross_attn = DiTAttention(dim, ctx_dim, heads, dim // heads)
        self.mlp = DiTMLP(dim, dim * 4)
        self.adaln_modulation_self_attn = nn.Sequential(nn.SiLU(), nn.Linear(dim, lora_dim, bias=False), nn.Linear(lora_dim, 3 * dim, bias=False))
        self.adaln_modulation_cross_attn = nn.Sequential(nn.SiLU(), nn.Linear(dim, lora_dim, bias=False), nn.Linear(lora_dim, 3 * dim, bias=False))
        self.adaln_modulation_mlp = nn.Sequential(nn.SiLU(), nn.Linear(dim, lora_dim, bias=False), nn.Linear(lora_dim, 3 * dim, bias=False))

    def _mod(self, mod, emb, lora, x, ln_eps=1e-6, fp16_ln=False):
        sh, sc, gt = (mod(emb) + lora).chunk(3, dim=-1)
        xn = safe_ln(x, ln_eps, fp16_ln).to(emb.dtype)
        return xn * (1.0 + sc) + sh, gt

    def forward(self, x, emb, ctx, cos, sin, lora, res_dtype=torch.float32, ln_eps=1e-6):
        xn, gt = self._mod(self.adaln_modulation_self_attn, emb, lora, x, ln_eps, res_dtype == torch.float16)
        x = x.to(res_dtype) + gt.to(res_dtype) * self.self_attn(xn, None, cos, sin).to(res_dtype)
        xn, gt = self._mod(self.adaln_modulation_cross_attn, emb, lora, x, ln_eps, res_dtype == torch.float16)
        x = x + gt.to(res_dtype) * self.cross_attn(xn, ctx).to(res_dtype)
        xn, gt = self._mod(self.adaln_modulation_mlp, emb, lora, x, ln_eps, res_dtype == torch.float16)
        return x + gt.to(res_dtype) * self.mlp(xn).to(res_dtype)


class Timesteps(nn.Module):
    def __init__(self, dim=2048):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        exp = -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half
        ang = t.flatten().float()[:, None] * torch.exp(exp)[None, :]
        return torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1).view(t.shape[0], 1, self.dim)


class TimestepEmbedding(nn.Module):
    def __init__(self, dim=2048):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=False)
        self.linear_2 = nn.Linear(dim, 3 * dim, bias=False)

    def forward(self, sample):
        return sample, self.linear_2(F.silu(self.linear_1(sample)))


class PatchEmbed(nn.Module):
    def __init__(self, in_ch=17, out_ch=2048):
        super().__init__()
        self.proj = nn.ModuleList([nn.Identity(), nn.Linear(in_ch * 4, out_ch, bias=False)])

    def forward(self, x):
        b, c, _, h, w = x.shape
        x = x.squeeze(2).view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)
        return self.proj[1](x)


class FinalLayer(nn.Module):
    def __init__(self, dim=2048, out_ch=64, lora_dim=256):
        super().__init__()
        self.linear = nn.Linear(dim, out_ch, bias=False)
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, lora_dim, bias=False), nn.Linear(lora_dim, 2 * dim, bias=False))

    def forward(self, x, emb, lora, ln_eps=1e-6, fp16_ln=False):
        sh, sc = (self.adaln_modulation(emb) + lora[:, :, : 2 * x.shape[-1]]).chunk(2, dim=-1)
        xn = safe_ln(x, ln_eps, fp16_ln).to(emb.dtype)
        return self.linear(xn * (1.0 + sc) + sh)


class AnimaDiT(nn.Module):
    def __init__(self, n_blocks=28, dim=2048):
        super().__init__()
        self.t_embedder = nn.ModuleList([Timesteps(dim), TimestepEmbedding(dim)])
        self.t_embedding_norm = RMSNorm(dim)
        self.x_embedder = PatchEmbed(17, dim)
        self.blocks = nn.ModuleList([DiTBlock(dim, 1024, 16, 256) for _ in range(n_blocks)])
        self.final_layer = FinalLayer(dim, 64, 256)

    def forward(self, x_lat, t, ctx, res_dtype=torch.float32, ln_eps=1e-6):
        b, _, _, h, w = x_lat.shape
        pad = torch.zeros(b, 1, 1, h, w, dtype=x_lat.dtype, device=x_lat.device)
        x = self.x_embedder(torch.cat([x_lat, pad], dim=1))
        cos, sin = rope_3d_cos_sin(1, h // 2, w // 2, 128, x_lat.device)
        emb, lora = self.t_embedder[1](self.t_embedder[0](t).to(x.dtype))
        emb = self.t_embedding_norm(emb)
        for blk in self.blocks:
            x = blk(x, emb, ctx, cos, sin, lora, res_dtype=res_dtype, ln_eps=ln_eps)
        out = self.final_layer(x.to(ctx.dtype), emb, lora, ln_eps=ln_eps, fp16_ln=(res_dtype == torch.float16))
        return out.view(b, h // 2, w // 2, 2, 2, 16).permute(0, 5, 1, 3, 2, 4).reshape(b, 16, 1, h, w)
