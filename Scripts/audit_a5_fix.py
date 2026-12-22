import argparse, gc, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_dit as cd
import convert_text as ct_mod
import convert_vae as cv

def fast_dit_attn(self, q, k, v, qn, kn, cos, sin):
    s, tc = q.shape[3], k.shape[3]
    q4 = qn(q.view(1, cd.H, cd.DH, s))
    k4 = kn(k.view(1, cd.H, cd.DH, tc))
    v4 = v.view(1, cd.H, cd.DH, tc)
    if cos is not None:
        q4, k4 = cd.rope4d(q4, cos, sin), cd.rope4d(k4, cos, sin)
    out = F.scaled_dot_product_attention(q4.transpose(2, 3), k4.transpose(2, 3), v4.transpose(2, 3))
    return out.transpose(2, 3).reshape(1, cd.H * cd.DH, 1, s)

def fast_qwen_fwd(self, x, c, s, mask):
    T = self.T
    h = self.n1(x)
    q4 = ct_mod.rope_half(self.qn(self.q(h).view(1, 16, 128, T)), c, s)
    k4 = ct_mod.rope_half(self.kn(self.k(h).view(1, 8, 128, T)), c, s).repeat_interleave(2, dim=1)
    v4 = self.v(h).view(1, 8, 128, T).repeat_interleave(2, dim=1)
    am = mask.view(1, 1, T, T).transpose(2, 3)
    out = F.scaled_dot_product_attention(q4.transpose(2, 3), k4.transpose(2, 3), v4.transpose(2, 3), attn_mask=am)
    x = x + self.o(out.transpose(2, 3).reshape(1, 2048, 1, T))
    h = self.n2(x)
    return x + self.down(F.silu(self.gate(h)) * self.up(h))

def fast_ad_attn(self, x, ctx, c, s, k_mask):
    T = self.T
    q4 = ct_mod.rope_half(self.qn(self.q(x).view(1, 16, 64, T)), c, s)
    k4 = ct_mod.rope_half(self.kn(self.k(ctx).view(1, 16, 64, T)), c, s)
    v4 = self.v(ctx).view(1, 16, 64, T)
    am = k_mask.view(1, 1, 1, T)
    out = F.scaled_dot_product_attention(q4.transpose(2, 3), k4.transpose(2, 3), v4.transpose(2, 3), attn_mask=am)
    return self.o(out.transpose(2, 3).reshape(1, 1024, 1, T))

cd.DiTBlk._attn = fast_dit_attn
ct_mod.Qwen3Blk.forward = fast_qwen_fwd
ct_mod.AdapterAttn.forward = fast_ad_attn

def rope1d(T, dim, theta):
    half = dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / dim))
    pos = torch.arange(T, dtype=torch.float32)
    ang = torch.outer(freqs, pos).view(1, half, 1, T)
    return torch.cos(ang), torch.sin(ang)

def rope3d(hp, wp):
    dh = (cd.DH // 6) * 2
    dt = cd.DH - 2 * dh
    sr = torch.arange(0, dh, 2, dtype=torch.float32)[:dh // 2] / dh
    hf = 1.0 / ((10000.0 * (4.0 ** (dh / (dh - 2)))) ** sr)
    seq = torch.arange(max(hp, wp), dtype=torch.float32)
    et = torch.zeros(hp, wp, dt // 2)
    eh = torch.outer(seq[:hp], hf)[:, None, :].expand(hp, wp, -1)
    ew = torch.outer(seq[:wp], hf)[None, :, :].expand(hp, wp, -1)
    ang = torch.cat([et, eh, ew], dim=-1).reshape(hp * wp, cd.DH // 2).T.view(1, cd.DH // 2, 1, hp * wp)
    return torch.cos(ang), torch.sin(ang)

def q_per_channel(w):
    if w.numel() < 2097152:
        return w
    s = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / 127.0
    return torch.clamp(torch.round(w / s), -127.0, 127.0) * s

def q_act(t, s):
    return torch.clamp(torch.round(t / s), -127.0, 127.0) * s

def fp16_round(x):
    return x.half().float()

class FQConvSQ(torch.nn.Module):
    def __init__(self, conv, sin_v, sout_v, s_in=None, use_fp16=True):
        super().__init__()
        w = conv.weight.data.clone()
        if s_in is not None:
            self.register_buffer("inv_s", (1.0 / s_in).view(1, -1, 1, 1))
            w = w * s_in.view(1, -1, 1, 1)
        else:
            self.inv_s = None
        wq = q_per_channel(w)
        self.register_buffer("w", fp16_round(wq) if use_fp16 else wq)
        self.b = conv.bias.data.clone() if conv.bias is not None else None
        self.si = float(sin_v)
        self.so = float(sout_v)
        self.use_fp16 = use_fp16

    def forward(self, x):
        if self.inv_s is not None:
            x = x * self.inv_s
        if self.use_fp16:
            x = fp16_round(x)
        y = F.conv2d(q_act(x, self.si), self.w, self.b)
        if self.use_fp16:
            y = fp16_round(y)
        return q_act(y, self.so)

def build_quant_model(sd, scales, k_res=1.0, alpha=0.0, am_fc1=None, am_fc2=None, use_fp16=True):
    stem = cd.DiTStem(sd).eval()
    head = cd.DiTHead(sd, 32, 32).eval()
    if k_res != 1.0:
        stem.xproj.weight.data.div_(k_res)
    blks = [cd.DiTBlk(sd, i, 256).eval() for i in range(28)]
    if scales is not None:
        for i, b in enumerate(blks):
            if k_res != 1.0:
                b.so.weight.data.div_(k_res)
                b.co.weight.data.div_(k_res)
                b.fc2.weight.data.div_(k_res)
            for nm in ("sq", "sk", "sv", "so", "cq", "ck", "cv", "co"):
                c = getattr(b, nm)
                wq = q_per_channel(c.weight.data)
                c.weight.data.copy_(fp16_round(wq) if use_fp16 else wq)
            s1, s2 = None, None
            si1, so1 = scales[f"{i}_fc1_in"], scales[f"{i}_fc1_out"]
            si2, so2 = scales[f"{i}_fc2_in"], scales[f"{i}_fc2_out"] / k_res
            if alpha > 0.0:
                w1c = b.fc1.weight.data.abs().amax(dim=(0, 2, 3)).clamp(min=1e-5)
                w2c = b.fc2.weight.data.abs().amax(dim=(0, 2, 3)).clamp(min=1e-5)
                a1 = am_fc1[i].clamp(min=1e-5)
                a2 = am_fc2[i].clamp(min=1e-5)
                s1 = (a1.pow(alpha) / w1c.pow(1.0 - alpha)).clamp(1e-4, 1e4)
                s2 = (a2.pow(alpha) / w2c.pow(1.0 - alpha)).clamp(1e-4, 1e4)
                si1 = float(max((a1 / s1).max().item(), 0.013) / 127.0)
                si2 = float(max((a2 / s2).max().item(), 0.013) / 127.0)
            b.fc1 = FQConvSQ(b.fc1, si1, so1, s1, use_fp16=use_fp16)
            b.fc2 = FQConvSQ(b.fc2, si2, so2, s2, use_fp16=use_fp16)
    return stem, blks, head

def run_denoise(stem, blks, head, lat0, ctx, cos3, sin3, sigmas, tag, use_fp16=False, calib_steps=(), am_fc1=None, am_fc2=None, r_scales=None):
    lat = lat0.clone()
    vs = []
    res_max = 0.0
    for i in range(len(sigmas) - 1):
        t0 = time.time()
        li = fp16_round(lat) if use_fp16 else lat
        ts = fp16_round(cd.t_sin_vec(sigmas[i])) if use_fp16 else cd.t_sin_vec(sigmas[i])
        ci = fp16_round(ctx) if use_fp16 else ctx
        c3 = fp16_round(cos3) if use_fp16 else cos3
        s3 = fp16_round(sin3) if use_fp16 else sin3
        x, emb, lora = stem(li, ts)
        if use_fp16:
            x, emb, lora = fp16_round(x), fp16_round(emb), fp16_round(lora)
        want_c = i in calib_steps
        for bi, b in enumerate(blks):
            st = [] if want_c else None
            x = b(x, emb, lora, ci, c3, s3, st)
            if use_fp16:
                x = fp16_round(x)
            res_max = max(res_max, float(x.abs().max().item()))
            if want_c:
                xn, h1, a1, h2 = st[0]
                am_fc1[bi] = torch.maximum(am_fc1[bi], xn.abs().amax(dim=(0, 2, 3)))
                am_fc2[bi] = torch.maximum(am_fc2[bi], a1.abs().amax(dim=(0, 2, 3)))
                for nm, t in [("fc1_in", xn), ("fc1_out", h1), ("fc2_in", a1), ("fc2_out", h2)]:
                    key = f"{bi}_{nm}"
                    r_scales[key] = max(r_scales.get(key, 0.0), cd.pscale(t))
        v = head(x, emb, lora)
        if use_fp16:
            v = fp16_round(v)
        vs.append(v.clone())
        lat = lat + (sigmas[i + 1] - sigmas[i]) * v
        print(f"[{tag}] s{i+1} v={v.std():.3f}/{v.abs().max():.2f} lat={lat.std():.3f}/{lat.abs().max():.2f} ({time.time()-t0:.1f}s)", flush=True)
    print(f"[{tag}] MAX_RES={res_max:.1f}", flush=True)
    return lat, vs

def cmp(tag, v_ref, l_ref, v_t, l_t):
    c0 = F.cosine_similarity(v_t[0].flatten(), v_ref[0].flatten(), dim=0).item()
    c7 = F.cosine_similarity(v_t[-1].flatten(), v_ref[-1].flatten(), dim=0).item()
    cl = F.cosine_similarity(l_t.flatten(), l_ref.flatten(), dim=0).item()
    rl = (l_t - l_ref).norm().item() / l_ref.norm().item()
    print(f"CMP {tag:18s} s1_v={c0:.4f} s8_v={c7:.4f} lat_cos={cl:.4f} rel_l2={rl:.4f}", flush=True)

def save_png(dec, lat, path):
    rgb = dec(lat)
    arr = ((rgb[0].permute(1, 2, 0).clamp(-1.0, 1.0).numpy() * 0.5 + 0.5) * 255.0).astype(np.uint8)
    Image.fromarray(arr).save(path)
    print(f"Saved {path} rgb_std={rgb.std():.3f}", flush=True)
    return arr

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--t5-tok", required=True)
    ap.add_argument("--prompt", default="masterpiece, best quality, a cute anime girl with silver hair in a sunlit flower garden, detailed eyes, soft warm lighting")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 4)

    T = 512
    qtok = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-0.6B", "tokenizer.json"))
    ttok = Tokenizer.from_file(args.t5_tok)
    if not hasattr(qtok, "encode") and hasattr(qtok, "compile"):
        qtok = qtok.compile()
    if not hasattr(ttok, "encode") and hasattr(ttok, "compile"):
        ttok = ttok.compile()
    qids = qtok.encode(args.prompt, add_special_tokens=False).ids[:T]
    qlen = max(1, len(qids))
    qids = qids + [151643] * (T - len(qids))
    tids = ttok.encode(args.prompt).ids
    if not tids or tids[-1] != 1:
        tids = tids[:T - 1] + [1]
    tids = tids[:T]
    tlen = max(1, len(tids))
    tids = tids + [0] * (T - len(tids))

    # 1. Audit Qwen3 FP32 vs FP16 layer peaks
    qsd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors"), device="cpu")
    qx = qsd["model.embed_tokens.weight"][torch.tensor(qids)].float().T.unsqueeze(0).unsqueeze(2)
    qm = ct_mod.Qwen3Enc(qsd, 28, 1e-6, T).eval()
    del qsd
    qc, qs = rope1d(T, 128, 1_000_000.0)
    mask = torch.full((1, T, 1, T), -10000.0)
    for q in range(T):
        mask[0, :min(q + 1, qlen), 0, q] = 0.0
    q_peaks = []
    hooks = []
    for i, blk in enumerate(qm.blks):
        def mk(idx):
            return lambda _m, _inp, out: q_peaks.append((idx, float(out.abs().max().item())))
        hooks.append(blk.register_forward_hook(mk(i)))
    with torch.no_grad():
        qh32 = qm(qx, qc, qs, mask)
    for h in hooks:
        h.remove()
    top5 = sorted(q_peaks, key=lambda x: -x[1])[:5]
    print("Qwen3 FP32 top-5 layer max:", [(i, round(v, 1)) for i, v in top5], flush=True)

    # Check Qwen3 residual FP16 sim
    with torch.no_grad():
        hx = fp16_round(qx)
        cc, ss = fp16_round(qc).view(1, 1, 64, T), fp16_round(qs).view(1, 1, 64, T)
        mm = fp16_round(mask)
        for blk in qm.blks:
            hx = fp16_round(blk(hx, cc, ss, mm))
        qh16 = fp16_round(qm.norm(hx))
    del qm
    print(f"Qwen3 FP16 vs FP32 valid: cos={F.cosine_similarity(qh16[...,:qlen].flatten(), qh32[...,:qlen].flatten(), dim=0).item():.5f} nan={int(torch.isnan(qh16).sum())}", flush=True)

    dsd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors"), device="cpu")
    te = dsd["model.diffusion_model.llm_adapter.embed.weight"][torch.tensor(tids)].float().T.unsqueeze(0).unsqueeze(2)
    am = ct_mod.LLMAdapterMod(dsd, T, 6).eval()
    tc, ts = rope1d(T, 64, 10_000.0)
    sa_m = torch.zeros(1, T, 1, 1); sa_m[:, tlen:, :, :] = -10000.0
    ca_m = torch.zeros(1, T, 1, 1); ca_m[:, qlen:, :, :] = -10000.0
    tv = torch.zeros(1, 1, 1, T); tv[:, :, :, :tlen] = 1.0
    with torch.no_grad():
        ctx32 = am(qh32, te, tc, ts, sa_m, ca_m, tv)
        ctx16 = fp16_round(am(qh16, fp16_round(te), fp16_round(tc), fp16_round(ts), sa_m, ca_m, tv))
    del am, qh32, qh16
    print(f"Adapter ctx FP16 vs FP32 valid: cos={F.cosine_similarity(ctx16[...,:tlen].flatten(), ctx32[...,:tlen].flatten(), dim=0).item():.5f} max32={ctx32.abs().max():.2f} max16={ctx16.abs().max():.2f}", flush=True)

    cos3, sin3 = rope3d(32, 32)
    sigmas = [(3.0 * (8 - i) / 8) / (1.0 + 2.0 * (8 - i) / 8) for i in range(9)]
    torch.manual_seed(42)
    lat0 = torch.randn(1, 16, 64, 64)

    with torch.no_grad():
        # randn scales
        torch.manual_seed(0)
        st_tmp = cd.DiTStem(dsd).eval()
        samples = [[*st_tmp(torch.randn(1, 16, 64, 64), cd.t_sin_vec(t)), torch.randn(1, cd.CTX, 1, cd.TCTX)] for t in (0.92, 0.55, 0.18)]
        randn_scales = {}
        for i in range(28):
            blk = cd.DiTBlk(dsd, i, 256).eval()
            st = []
            for sp in samples:
                sp[0] = blk(sp[0], sp[1], sp[2], sp[3], cos3, sin3, st)
            for idx, nm in [(0, "fc1_in"), (1, "fc1_out"), (2, "fc2_in"), (3, "fc2_out")]:
                randn_scales[f"{i}_{nm}"] = max(cd.pscale(x[idx]) for x in st)
        del samples, st_tmp; gc.collect()

        # 1. FP32 ref (on-the-fly calib, zero RAM bloat)
        am_fc1 = [torch.zeros(cd.D) for _ in range(28)]
        am_fc2 = [torch.zeros(cd.HID) for _ in range(28)]
        real_scales = {}
        st, bl, hd = build_quant_model(dsd, None, k_res=1.0, use_fp16=False)
        lat_ref, vs_ref = run_denoise(st, bl, hd, lat0, ctx32, cos3, sin3, sigmas, "ref_fp32", use_fp16=False, calib_steps=(0, 2, 4, 6), am_fc1=am_fc1, am_fc2=am_fc2, r_scales=real_scales)
        del st, bl, hd; gc.collect()

        # 2. Current NaKli sim (randn + k_res=1 + FP16 ctx/res)
        st, bl, hd = build_quant_model(dsd, randn_scales, k_res=1.0, alpha=0.0, use_fp16=True)
        lat_k1, vs_k1 = run_denoise(st, bl, hd, lat0, ctx16, cos3, sin3, sigmas, "a5_randn_k1_fp16", use_fp16=True)
        del st, bl, hd; gc.collect()

        # 3. Real calib + k_res=8 + FP16
        st, bl, hd = build_quant_model(dsd, real_scales, k_res=8.0, alpha=0.0, use_fp16=True)
        lat_r8, vs_r8 = run_denoise(st, bl, hd, lat0, ctx16, cos3, sin3, sigmas, "a5_real_k8_fp16", use_fp16=True)
        del st, bl, hd; gc.collect()

        # 4. SmoothQuant 0.5 + real + k_res=8 + FP16
        st, bl, hd = build_quant_model(dsd, real_scales, k_res=8.0, alpha=0.5, am_fc1=am_fc1, am_fc2=am_fc2, use_fp16=True)
        lat_sq5, vs_sq5 = run_denoise(st, bl, hd, lat0, ctx16, cos3, sin3, sigmas, "a5_sq05_k8_fp16", use_fp16=True)
        del st, bl, hd; gc.collect()

        # 5. SmoothQuant 0.65 + real + k_res=8 + FP16
        st, bl, hd = build_quant_model(dsd, real_scales, k_res=8.0, alpha=0.65, am_fc1=am_fc1, am_fc2=am_fc2, use_fp16=True)
        lat_sq65, vs_sq65 = run_denoise(st, bl, hd, lat0, ctx16, cos3, sin3, sigmas, "a5_sq065_k8_fp16", use_fp16=True)
        del st, bl, hd, dsd; gc.collect()

        cmp("a5_randn_k1_fp16", vs_ref, lat_ref, vs_k1, lat_k1)
        cmp("a5_real_k8_fp16", vs_ref, lat_ref, vs_r8, lat_r8)
        cmp("a5_sq05_k8_fp16", vs_ref, lat_ref, vs_sq5, lat_sq5)
        cmp("a5_sq065_k8_fp16", vs_ref, lat_ref, vs_sq65, lat_sq65)

        vsd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors"), device="cpu")
        dec = cv.WanDec2D(vsd).eval()
        del vsd
        a0 = save_png(dec, lat_ref, os.path.join(args.out_dir, "ref_fp32.png"))
        a1 = save_png(dec, lat_k1, os.path.join(args.out_dir, "a5_randn_k1_fp16.png"))
        a2 = save_png(dec, lat_r8, os.path.join(args.out_dir, "a5_real_k8_fp16.png"))
        a3 = save_png(dec, lat_sq5, os.path.join(args.out_dir, "a5_sq05_k8_fp16.png"))
        a4 = save_png(dec, lat_sq65, os.path.join(args.out_dir, "a5_sq065_k8_fp16.png"))
        Image.fromarray(np.concatenate([a0, a1, a2, a3, a4], axis=1)).save(os.path.join(args.out_dir, "strip_audit2.png"))
