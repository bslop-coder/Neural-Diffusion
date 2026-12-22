import argparse, gc, math, os, sys, time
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

class FQConv(torch.nn.Module):
    def __init__(self, conv, sin_v, sout_v):
        super().__init__()
        self.w = q_per_channel(conv.weight.data.clone())
        self.b = conv.bias.data.clone() if conv.bias is not None else None
        self.si = float(sin_v)
        self.so = float(sout_v)
    def forward(self, x):
        y = F.conv2d(q_act(x, self.si), self.w, self.b)
        return q_act(y, self.so)

def build_blks(sd, scales=None):
    blks = [cd.DiTBlk(sd, i, 256).eval() for i in range(28)]
    if scales is not None:
        for i, b in enumerate(blks):
            for nm in ("sq", "sk", "sv", "so", "cq", "ck", "cv", "co"):
                c = getattr(b, nm)
                c.weight.data.copy_(q_per_channel(c.weight.data))
            b.fc1 = FQConv(b.fc1, scales[f"{i}_fc1_in"], scales[f"{i}_fc1_out"])
            b.fc2 = FQConv(b.fc2, scales[f"{i}_fc2_in"], scales[f"{i}_fc2_out"])
    return blks

def run_denoise(stem, blks, head, lat0, ctx, cos3, sin3, sigmas, tag, capture_steps=(), scale_acc=None):
    lat = lat0.clone()
    vs = []
    for i in range(len(sigmas) - 1):
        t0 = time.time()
        x, emb, lora = stem(lat, cd.t_sin_vec(sigmas[i]))
        want_cap = (scale_acc is not None) and (i in capture_steps)
        for bi, b in enumerate(blks):
            st = [] if want_cap else None
            x = b(x, emb, lora, ctx, cos3, sin3, st)
            if want_cap:
                tup = st[0]
                for idx, nm in [(0, "fc1_in"), (1, "fc1_out"), (2, "fc2_in"), (3, "fc2_out")]:
                    k = f"{bi}_{nm}"
                    scale_acc[k] = max(scale_acc.get(k, 0.0), cd.pscale(tup[idx]))
                del st, tup
        v = head(x, emb, lora)
        vs.append(v.clone())
        lat = lat + (sigmas[i + 1] - sigmas[i]) * v
        print(f"[{tag}] step {i+1}/{len(sigmas)-1} sigma={sigmas[i]:.3f} v={v.std():.3f}/{v.abs().max():.2f} lat={lat.std():.3f}/{lat.abs().max():.2f} ({time.time()-t0:.1f}s)", flush=True)
    return lat, vs

def save_png(dec, lat, path):
    rgb = dec(lat)
    arr = ((rgb[0].permute(1, 2, 0).clamp(-1.0, 1.0).numpy() * 0.5 + 0.5) * 255.0).astype(np.uint8)
    Image.fromarray(arr).save(path)
    print(f"Saved {path} rgb={rgb.min():.2f}/{rgb.max():.2f}/std={rgb.std():.2f}", flush=True)
    return arr

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--t5-tok", required=True)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--prompt", default="masterpiece, best quality, a cute anime girl with silver hair in a sunlit flower garden, detailed eyes, soft warm lighting")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 4)
    print("Threads:", torch.get_num_threads(), flush=True)

    T = 512
    qtok = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-0.6B", "tokenizer.json"))
    ttok = Tokenizer.from_file(args.t5_tok)
    if hasattr(qtok, "compile"): qtok = qtok.compile()
    if hasattr(ttok, "compile"): ttok = ttok.compile()
    qids = qtok.encode(args.prompt, add_special_tokens=False).ids[:T]
    qlen = max(1, len(qids))
    qids = qids + [151643] * (T - len(qids))
    tids = ttok.encode(args.prompt).ids
    if not tids or tids[-1] != 1:
        tids = tids[:T - 1] + [1]
    tids = tids[:T]
    tlen = max(1, len(tids))
    tids = tids + [0] * (T - len(tids))
    print(f"Tokens: qlen={qlen} tlen={tlen}", flush=True)

    qsd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/text_encoders/qwen_3_06b_base.safetensors"), device="cpu")
    qx = qsd["model.embed_tokens.weight"][torch.tensor(qids)].float().T.unsqueeze(0).unsqueeze(2)
    qm = ct_mod.Qwen3Enc(qsd, 28, 1e-6, T).eval()
    del qsd
    qc, qs = rope1d(T, 128, 1_000_000.0)
    mask = torch.full((1, T, 1, T), -10000.0)
    for q in range(T):
        mask[0, :min(q + 1, qlen), 0, q] = 0.0
    with torch.no_grad():
        qh = qm(qx, qc, qs, mask)
    del qm
    print(f"qwen_h valid std={qh[...,:qlen].std():.3f} max={qh[...,:qlen].abs().max():.2f}", flush=True)

    dsd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/diffusion_models/anima-turbo-v1.1.safetensors"), device="cpu")
    te = dsd["model.diffusion_model.llm_adapter.embed.weight"][torch.tensor(tids)].float().T.unsqueeze(0).unsqueeze(2)
    am = ct_mod.LLMAdapterMod(dsd, T, 6).eval()
    tc, ts = rope1d(T, 64, 10_000.0)
    sa_m = torch.zeros(1, T, 1, 1); sa_m[:, tlen:, :, :] = -10000.0
    ca_m = torch.zeros(1, T, 1, 1); ca_m[:, qlen:, :, :] = -10000.0
    tv = torch.zeros(1, 1, 1, T); tv[:, :, :, :tlen] = 1.0
    with torch.no_grad():
        ctx = am(qh, te, tc, ts, sa_m, ca_m, tv)
    del am, qh
    print(f"ctx valid std={ctx[...,:tlen].std():.3f} max={ctx[...,:tlen].abs().max():.2f} tail_max={ctx[...,tlen:].abs().max():.2e}", flush=True)

    # randn calib scales (exact copy of convert_dit.py)
    stem = cd.DiTStem(dsd).eval()
    head = cd.DiTHead(dsd, 32, 32).eval()
    cos3, sin3 = rope3d(32, 32)
    torch.manual_seed(0)
    with torch.no_grad():
        samples = [[*stem(torch.randn(1, 16, 64, 64), cd.t_sin_vec(t)), torch.randn(1, cd.CTX, 1, cd.TCTX)] for t in (0.92, 0.55, 0.18)]
        randn_scales = {}
        for i in range(28):
            blk = cd.DiTBlk(dsd, i, 256).eval()
            st = []
            for sp in samples:
                sp[0] = blk(sp[0], sp[1], sp[2], sp[3], cos3, sin3, st)
            for idx, nm in [(0, "fc1_in"), (1, "fc1_out"), (2, "fc2_in"), (3, "fc2_out")]:
                randn_scales[f"{i}_{nm}"] = max(cd.pscale(x[idx]) for x in st)
        del samples

        sigmas = [(3.0 * (args.steps - i) / args.steps) / (1.0 + 2.0 * (args.steps - i) / args.steps) for i in range(args.steps + 1)]
        torch.manual_seed(42)
        lat0 = torch.randn(1, 16, 64, 64)

        # 1. FP32 ref (stream real-trajectory calib scales on steps 0, 3, 6)
        blks_ref = build_blks(dsd, None)
        real_scales = {}
        lat_ref, vs_ref = run_denoise(stem, blks_ref, head, lat0, ctx, cos3, sin3, sigmas, "ref_fp32", capture_steps=(0, 3, 6), scale_acc=real_scales)
        del blks_ref; gc.collect()
        print("Scale ratios (real/randn) med:", round(float(np.median([real_scales[k] / randn_scales[k] for k in real_scales])), 3),
              "max:", round(float(max(real_scales[k] / randn_scales[k] for k in real_scales)), 3), flush=True)

        # 2. Current a5 (randn calib)
        blks_r = build_blks(dsd, randn_scales)
        lat_r, vs_r = run_denoise(stem, blks_r, head, lat0, ctx, cos3, sin3, sigmas, "a5_randn")
        del blks_r; gc.collect()

        # 3. Same a5 W8A8 with real-trajectory calib
        blks_q = build_blks(dsd, real_scales)
        lat_q, vs_q = run_denoise(stem, blks_q, head, lat0, ctx, cos3, sin3, sigmas, "a5_real")
        del blks_q, dsd; gc.collect()

        for tag, vs, lt in [("a5_randn", vs_r, lat_r), ("a5_real", vs_q, lat_q)]:
            c0 = F.cosine_similarity(vs[0].flatten(), vs_ref[0].flatten(), dim=0).item()
            cl = F.cosine_similarity(lt.flatten(), lat_ref.flatten(), dim=0).item()
            rl = (lt - lat_ref).norm().item() / lat_ref.norm().item()
            print(f"CMP {tag} vs ref_fp32: step0_v_cos={c0:.4f} final_lat_cos={cl:.4f} rel_l2={rl:.4f}", flush=True)

        vsd = load_file(hf_hub_download("circlestone-labs/Anima", "split_files/vae/qwen_image_vae.safetensors"), device="cpu")
        dec = cv.WanDec2D(vsd).eval()
        del vsd
        a0 = save_png(dec, lat_ref, os.path.join(args.out_dir, "ref_fp32.png"))
        a1 = save_png(dec, lat_r, os.path.join(args.out_dir, "a5_randn.png"))
        a2 = save_png(dec, lat_q, os.path.join(args.out_dir, "a5_real.png"))
        Image.fromarray(np.concatenate([a0, a1, a2], axis=1)).save(os.path.join(args.out_dir, "strip_ref_randn_real.png"))
